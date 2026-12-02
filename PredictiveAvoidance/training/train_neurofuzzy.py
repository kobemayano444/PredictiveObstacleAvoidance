"""Train a genuine adaptive Gaussian Sugeno neuro-fuzzy collision-risk model.

Ground truth: simplified 1D constant-relative-velocity approach simulator.
The label indicates predicted frontal clearance < robot+obstacle safety radius
within a 2.5 s time window, using hidden noise-free dynamics.
Training sees noisy current range and noisy measured closing rate only.
Both rule centers/widths (premises) and consequents are updated by Adam.
This establishes ML, but synthetic accuracy is NOT Webots collision performance.

Requirements: pip install numpy
Usage: python training/train_neurofuzzy.py
"""
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'controllers' / 'predictive_robot' / 'risk_model.json'
D_RANGE = (0.15, 3.5)
V_RANGE = (-0.70, 1.60)
HORIZON_S = 2.5
SAFETY_CLEARANCE_M = 0.55


def make_data(size, seed):
    rng = np.random.default_rng(seed)
    # Sample both benign and hazardous motion. The physical state used for
    # labels is kept separate from noisy features observed by the model.
    d_true = rng.uniform(D_RANGE[0], D_RANGE[1], size)
    v_true = rng.uniform(V_RANGE[0], V_RANGE[1], size)
    # First-order 1D constant relative velocity and short prediction horizon.
    would_contact = ((d_true <= SAFETY_CLEARANCE_M) |
                     ((v_true > 0) & ((d_true-SAFETY_CLEARANCE_M)/np.maximum(v_true, 1e-9) <= HORIZON_S)))
    noisy_depth = np.clip(d_true + rng.normal(0.0, 0.045, size), *D_RANGE)
    noisy_rate = np.clip(v_true + rng.normal(0.0, 0.10, size), *V_RANGE)
    X = np.stack(((noisy_depth-D_RANGE[0])/(D_RANGE[1]-D_RANGE[0]),
                  (noisy_rate-V_RANGE[0])/(V_RANGE[1]-V_RANGE[0])), axis=1)
    return X, would_contact.astype(np.float64)


def forward(X, C, logs, W, bias):
    widths = np.exp(logs)
    dif = X[:,None,:]-C[None,:,:]
    q = dif/widths[None,:,:]
    logits = -0.5*np.sum(q*q, axis=-1)
    logits -= logits.max(axis=1, keepdims=True)
    a = np.exp(logits)
    a /= a.sum(axis=1, keepdims=True)
    z = a@W + bias
    prob = 1/(1+np.exp(-np.clip(z,-50,50)))
    return prob, a, dif, q, widths


def metrics(y, p):
    pred = (p>=0.5)
    tp = int(np.sum((pred == 1) & (y==1)))
    tn = int(np.sum((pred == 0) & (y==0)))
    fp = int(np.sum((pred == 1) & (y==0)))
    fn = int(np.sum((pred == 0) & (y==1)))
    return {'n':len(y), 'accuracy':round((tp+tn)/len(y),4),
            'precision':round(tp/max(tp+fp,1),4),
            'recall':round(tp/max(tp+fn,1),4),
            'f1':round(2*tp/max(2*tp+fp+fn,1),4),
            'tp':tp,'tn':tn,'fp':fp,'fn':fn}


def train():
    X, y = make_data(7000, 12)
    X_test, y_test = make_data(2000, 872)  # Independent held-out RNG
    rng = np.random.default_rng(2026)
    C = np.array([[d,v] for d in (0.15,0.50,0.85) for v in (0.15,0.50,0.85)])
    # Nine Gaussian fuzzy rules, each with two antecedent membership parameters.
    logs = np.full((9,2), math.log(0.30))
    W = rng.normal(0, 0.25, size=9)
    bias = np.array(-0.2)
    params = [C,logs,W,bias]
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    t = 0
    lr = 0.018
    for epoch in range(110):
        for inds in np.array_split(rng.permutation(len(y)), 28):
            xb, yb = X[inds], y[inds]
            p,a,dif,q,widths = forward(xb,C,logs,W,bias)
            delta = (p-yb)/len(yb)
            gW = a.T@delta
            gb = np.asarray(np.sum(delta))
            weighted = a@W
            gz = delta[:,None]*a*(W[None,:]-weighted[:,None])
            gC = np.sum(gz[:,:,None]*(dif/(widths[None,:,:]**2)), axis=0)
            glogs = np.sum(gz[:,:,None]*(q*q), axis=0)
            grads=[gC,glogs,gW,gb]
            t+=1
            for i,(theta,grad) in enumerate(zip(params,grads)):
                np.clip(grad,-2.0,2.0,out=grad)
                mom[i][...] = 0.9*mom[i]+0.1*grad
                vel[i][...] = 0.999*vel[i]+0.001*grad*grad
                theta[...] -= lr*(mom[i]/(1-0.9**t))/(np.sqrt(vel[i]/(1-0.999**t))+1e-8)
            np.clip(C,0,1,out=C)
            np.clip(logs,math.log(0.10),math.log(1.0),out=logs)
            np.clip(W,-15,15,out=W)
            np.clip(bias,-15,15,out=bias)
    p_train = forward(X,C,logs,W,bias)[0]
    p_test = forward(X_test,C,logs,W,bias)[0]
    summary={'train':metrics(y,p_train),'held_out_synthetic_test':metrics(y_test,p_test),
             'method':'Gaussian product fuzzy membership (9 rules), normalized Sugeno output, sigmoid, Adam-trained premises and consequents',
             'ground_truth':'1D constant-relative-velocity predicted contact within 2.5s; 0.55m safety clearance',
             'limitation':'Synthetic holdout is not Webots validation; no lateral crossing velocity, occlusion or stable object tracking'}
    model={'type':'trained_gaussian_sugeno_binary','input_features':['front_depth_m','relative_closing_speed_mps'],
           'normalization':[D_RANGE,V_RANGE], 'centers':C.round(8).tolist(),
           'widths':np.exp(logs).round(8).tolist(),
           'consequents':W.round(8).tolist(), 'bias':round(float(bias),8),
           'training_summary':summary}
    OUT.write_text(json.dumps(model,indent=2)+'\n',encoding='utf-8')
    (HERE/'training_results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('Model saved:',OUT)
    print(json.dumps(summary, indent=2))
    return model


if __name__ == '__main__':
    train()
