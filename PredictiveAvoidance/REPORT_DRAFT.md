# Predictive Obstacle Avoidance in Webots Using a Trained Neuro-Fuzzy Risk Estimator

**Status:** Draft methodology with real *synthetic* classifier evaluation only. **Add actual Webots experiment results before submission.**

## Abstract (revise after Webots results)

We investigate reactive versus risk-aware navigation of a Pioneer 3-DX mobile robot in Webots R2025a under static and moving-obstacle scenarios. The reactive controller combines Kinect depth sectors, sonar proximity measurements, GPS/IMU heading, trajectory detour, and return-to-course control. The predictive controller augments it with a learned neuro-fuzzy short-horizon frontal collision-risk predictor, using temporal depth and relative closing speed. A nine-rule Gaussian Sugeno-style model is trained via Adam on simulated constant-relative-velocity approach cases labeled according to future proximity. It achieved **96.4% accuracy on a held-out synthetic set of 2,000 samples**; this does not establish any navigation advantage in Webots. We evaluate both controllers in matched Webots obstacle scenarios using completion rate, deviation, simulated time, and separately observed physical contacts. **[Add real Webots measurements and conclusions.]**

## Problem and motivation

Reaction to a distance threshold may be too late when an obstacle approaches quickly. A risk model based on both separation and closing rate can make the robot slow earlier and adjust avoidance decisions; trajectory recovery remains important after the obstacle passes.

## Related work

Pandey et al. (2019) investigated sensor-to-motor navigation using multiple adaptive neuro-fuzzy inference systems for static and dynamic obstacles. Our approach is **ANFIS-inspired rather than a full reproduction**: we train a small neuro-fuzzy **risk classifier**, not multiple end-to-end left/right motor ANFIS controllers. Compare methodological scope honestly.

## Simulation setup

- Webots R2025a, Pioneer 3-DX; 25 × 25 m RectangleArena with boundary walls
- Kinect RGB and range finder, sonar (so0–so15), GPS, InertialUnit
- Scenarios: one stationary wooden box, one crossing moving box, both boxes; box motion controlled by separate Supervisor
- Both controllers use identical starting pose and scene configuration in each paired comparison

## Baseline controller

Reactive finite-state navigation (`TRACK`, `DETOUR`, `RETURN`), sonar-based side escape, depth-based frontal avoidance, GPS/IMU heading error correction, distance/time trial guards. The baseline is not guaranteed to be collision-free; review videos/logs.

## Learned neuro-fuzzy risk model

Input vector: `x = [d_front, observed_closing_rate]`. Closing rate is estimated from stable consecutive front depth readings; noisy/occluded depth causes missing or invalid rates. A separately logged first-order ego-motion correction does not constitute object-specific velocity tracking.

Training data: 7,000 synthetic noisy samples with analytical labels generated from a 1D constant-relative-velocity collision-in-2.5-seconds criterion; 2,000 separately generated holdout samples. A 0.55 m safety clearance defines contact in synthetic scenarios. The label generator sees noise-free simulated dynamics; trained predictor sees noisy current distance and closing rate only.

Architecture: **9 fuzzy rules**, each with a Gaussian antecedent for two inputs. Their firing strengths are normalized. A weighted zero-order Sugeno output and sigmoid produce a risk estimate in [0,1]. **Gaussian centers, widths, and consequent weights are learned** using Adam/backpropagation. This is actual supervised parameter learning, not merely fixed expert fuzzy rules. Saved parameters are loaded by the Webots controller for pure Python inference.

**Synthetic model results (not Webots):**

| Metric | Train (7,000) | Held-out synthetic (2,000) |
|---|---:|---:|
| Accuracy | 96.34% | 96.40% |
| Precision | 96.48% | 95.25% |
| Recall | 96.31% | 97.71% |
| F1 | 96.40% | 96.46% |

The holdout is drawn from the *same simplified simulator distribution*, so the numbers are not evidence of transfer to 2D moving obstacles. Our model is a short-horizon frontal closing-risk estimator; it is not a full multi-object tracking system.

## Control integration

When AI risk increases, forward wheel speeds are reduced and avoidance can initiate at larger front distances, while the existing state machine handles the detour and recovery. The existing emergency frontal and side-sonar responses remain as safety fallbacks. No Supervisor object ground-truth position is given to the AI at runtime.

## Webots experiment design — fill with observed values only

| Scenario | Controller | Outcome (SUCCESS/FAILED/STALLED) | Time (s) | Max lateral offset (m) | Observed collisions | Notes |
|---|---|---|---|---|---|---|
| Static box 1 | Reactive | TBD | TBD | TBD | TBD | TBD |
| Static box 1 | AI | TBD | TBD | TBD | TBD | TBD |
| Static box 2 | Reactive | TBD | TBD | TBD | TBD | TBD |
| Static box 2 | AI | TBD | TBD | TBD | TBD | TBD |
| Moving box 1 | Reactive | TBD | TBD | TBD | TBD | TBD |
| Moving box 1 | AI | TBD | TBD | TBD | TBD | TBD |
| Moving box 2 | Reactive | TBD | TBD | TBD | TBD | TBD |
| Moving box 2 | AI | TBD | TBD | TBD | TBD | TBD |

Save paired console text and predictive CSV; render graphs from actual recorded data only. A `TRIAL FINISHED (SUCCESS)` console label means the state and progress conditions succeeded; it does **not** prove that the Pioneer never hit a box.

## Discussion and limitations — fill after trials

Do trained predictions lower speed before the 1.4 m reactive threshold? Does that increase safety or unnecessarily slow navigation? Did crossing objects leave the frontal ROI? Does the nonphysical Supervisor motion push the robot? Did side escape oscillate? Discuss failure cases rather than assuming model superiority. Note that training on synthetic 1D encounters is a major simplification relative to the full MANFIS literature.

## Conclusion — fill after trials

State factual successes/failures and observed tradeoffs. Do not claim real-time 2D trajectory prediction, collision-free navigation, or superiority without corresponding Webots evidence.

## Reference

A. Pandey, A. K. Kashyap, D. R. Parhi, and B. K. Patle, “Autonomous mobile robot navigation between static and dynamic obstacles using multiple ANFIS architecture,” *World Journal of Engineering*, vol. 16, no. 2, pp. 275–286, 2019, doi: 10.1108/WJE-03-2018-0092.
