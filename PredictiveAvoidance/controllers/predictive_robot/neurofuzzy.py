"""Pure-Python inference for a trained Gaussian Sugeno neuro-fuzzy risk model.

Training takes place offline with NumPy; Webots only needs standard Python.
Input features: current front depth (m), observed relative closing speed (m/s).
Output: model-estimated short-horizon frontal collision risk [0, 1].
No object tracking, lateral-velocity inference, or collision guarantee.
"""
import json
import math
from pathlib import Path


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


class NeuroFuzzyRisk:
    def __init__(self, model_path):
        source = Path(model_path)
        model = json.loads(source.read_text(encoding='utf-8'))
        if model.get('type') != 'trained_gaussian_sugeno_binary':
            raise ValueError('Unknown trained model format')
        self.ranges = model['normalization']
        self.centers = model['centers']
        self.widths = model['widths']
        self.consequents = model['consequents']
        self.bias = float(model['bias'])
        if not (len(self.centers) == len(self.widths) == len(self.consequents)):
            raise ValueError('Inconsistent rule count')

    def predict(self, depth_m, closing_mps):
        if not math.isfinite(depth_m) or depth_m <= 0:
            # Invalid Kinect input is unknown, not certified safe.
            return 0.0
        feats = (depth_m, closing_mps if math.isfinite(closing_mps) else 0.0)
        x = []
        for feature, bounds in zip(feats, self.ranges):
            lo, hi = bounds
            x.append(max(0.0, min(1.0, (feature-lo)/(hi-lo))))
        log_strengths = []
        for center, width in zip(self.centers, self.widths):
            log_strengths.append(-0.5 * sum(((v-c)/max(s, 0.03))**2 for v,c,s in zip(x,center,width)))
        offset = max(log_strengths)
        strengths = [math.exp(v-offset) for v in log_strengths]
        total = sum(strengths)
        logit = self.bias + sum(a*w for a,w in zip(strengths,self.consequents))/total
        return sigmoid(logit)
