# PredictiveAvoidance — three-day AI implementation patch

This folder is an **addition to your existing Webots R2025a project**, not a complete Webots world. Keep your working `worlds/*.wbt`, `controllers/reactive_robot/`, and `controllers/moving_obstacle/` unchanged.

## What is actually AI?

`training/train_neurofuzzy.py` trains a **nine-rule Gaussian Sugeno neuro-fuzzy model** with stochastic gradient-based **Adam**. It learns both Gaussian membership *centers and widths* and the rule *consequents*. The output is a learned probability-like **frontal contact risk in the next 2.5 seconds**, given current Kinect front range and estimated relative closing rate. The model weights are serialized in `controllers/predictive_robot/risk_model.json`.

**Important:** This is a small ANFIS-inspired trainable neuro-fuzzy network, **not** the complete multi-ANFIS motor-controller architecture of Pandey et al. Training labels come from **synthetic 1D constant-relative-velocity approach models**, with noisy sensor-like inputs; Webots runtime does not read object positions from the Supervisor. The model does not infer full 2D lateral obstacle trajectories. Our reported synthetic 96.4% held-out classification accuracy is **not a Webots navigation success rate**.

## Integration — step by step (Windows)

1. Back up `C:\Users\ivann\OneDrive\Documents\PredictiveAvoidance`.
2. Copy **only the folder `controllers/predictive_robot/`** from this patch into your existing project's `controllers/` folder. Its four files must remain together: `predictive_robot.py`, `prediction_core.py`, `neurofuzzy.py`, `risk_model.json`.
3. Copy `training/`, `analysis/`, and `tests/` next to `controllers/` if you want to reproduce training, model unit tests, or summarize results.
4. In Webots, use **File → Save World As** and create a separate `worlds/ai_dynamic_trial.wbt` (keep the working original intact).
5. Select **Pioneer3dx → controller**, change `reactive_robot` to **`predictive_robot`**. Keep `Robot → supervisor TRUE → controller "moving_obstacle"` as before when running dynamic trials.
6. Save, reset/reload world, play. In console, look for `PREDICTIVE + TRAINED NEURO-FUZZY AI CONTROLLER ACTIVE` and subsequent `PRED ... Risk=...` lines.
7. **Do not overwrite your reactive code.** For an identical baseline experiment, switch only the Pioneer controller back to `reactive_robot` in the same saved initial world.
8. Each predictive run overwrites `controllers/predictive_robot/predictive_trial_latest.csv`. Copy or rename it after each run, e.g. `results/predictive_dynamic_01.csv`.
9. Keep the real console output from reactive runs, e.g. `results/reactive_dynamic_01.txt`. Save screenshots or screen video for physical collisions. The `SUCCESS` console condition alone does not prove collision-free behavior.

## Re-train or verify model (optional; pre-trained weights included)

You do **not** need NumPy in Webots to run the included trained model. Only training requires it.

```powershell
cd "C:\Users\ivann\OneDrive\Documents\PredictiveAvoidance"
python -m pip install numpy
python training\train_neurofuzzy.py
python -m unittest discover -s tests -v
```

From your `results/` trial logs:

```powershell
python analysis\summarize_trials.py results\reactive_static_01.txt results\predictive_static_01.csv
```

## How prediction works

**Live features (not ground truth):** center depth in meters and relative depth closing speed `(old_d - new_d)/delta_t` from consecutive Kinect measurements. We reject rate samples after sharp depth jumps or large yaw changes; GPS/IMU provide first-order diagnostic ego-motion compensation. Depth samples are not robust individual-object tracks. We compute TTC separately for logging.

**AI:** 9 Gaussian fuzzy rules (distance × observed closing rate), normalized activation, learned rule consequents, sigmoid risk output. Higher learned risk -> earlier steering threshold and lower forward speed. Reactivity and side-sonar safety are retained from the original controller.

**Training data:** 7,000 generated noisy observations with known analytical future-contact labels; 2,000 independent generated examples for holdout. Contact label = distance below 0.55 m now, or contact predicted within 2.5 s for a straight-line, constant relative-velocity scenario. Real obstacle crossing, appearance/disappearance, and physical contact must be tested inside Webots. Synthetic validation and Webots validation must be distinguished in the report.

## Minimum meaningful comparison

1. Static box: two matched reactive/predictive runs.
2. Crossing moving box: at least two matched runs, same starting object positions and same Supervisor motion parameters.
3. Static + moving box: one paired stress test if time.

Record `result`, `sim time`, `max |offset|`, final |offset|, first braking/detour time, and **observed collisions** separately. Preserve failures and do not fabricate outcomes. You may find both algorithms fail; that is a valid engineering result.

## Known limitations

- This AI is a simplified frontal approach predictor; **not** general moving obstacle trajectory forecasting, full 2D tracking, or a trained motor-action policy.
- No collision-free guarantee. The moving wooden box is kinematically positioned by a Supervisor and can hit the robot while the robot is stopped.
- `inf` from Kinect means no valid measured range in that sector, **not proven empty space**. Sonar conversion from lookup tables should be checked in the world.
- Static and dynamic scenarios must be run from **saved, consistent initial conditions**. Set `TRIAL_DISTANCE_M` and `MAX_TRIAL_DISTANCE_M` to fit the arena.

## Attribution

A. Pandey, A. K. Kashyap, D. R. Parhi, and B. K. Patle, “Autonomous mobile robot navigation between static and dynamic obstacles using multiple ANFIS architecture,” *World Journal of Engineering*, vol. 16, no. 2, pp. 275–286, 2019. DOI: 10.1108/WJE-03-2018-0092.
