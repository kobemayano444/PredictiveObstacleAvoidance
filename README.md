# Predictive Obstacle Avoidance in Webots

**Hybrid Neuro-Fuzzy Risk Estimation and Side-Motion Tracking for a Pioneer 3-DX Robot**

This project simulates an autonomous Pioneer 3-DX robot navigating a sandy, uneven environment containing static obstacles (such as rocks, crates, and palm trees) and moving obstacles (a dog and a pedestrian). The main controller combines a trained neuro-fuzzy frontal risk estimator, Kinect depth sensing, sonar-based side-motion tracking, and a lane-based avoidance strategy with dynamic replanning.

**Simulation software:** Webots **R2025a**  
**Language:** Python 3  
**Main controller:** `predictive_stress`  
**Moving-obstacle Supervisor:** `crowd_scattered_42`

## Quick start — run the final simulation

> **For grading:** You do **not** need to train the AI model, run a setup/build script, or execute the controller manually from a terminal. Webots starts both controllers automatically when the world is played.

1. **Install Webots R2025a** from the [official Webots releases](https://github.com/cyberbotics/webots/releases/tag/R2025a). Ensure Python 3 is installed and available to Webots.
2. **Download or clone this entire repository**, preserving the `worlds/`, `controllers/`, and any project asset folders. Do not extract only the `.wbt` file.
3. **Launch Webots**, choose **File → Open World**, and open `worlds/scattered_arena_seed_42.wbt`. If the submitted beach world has been saved under another name, open that final `.wbt` file instead.
4. In the Scene Tree, confirm that:
   - The **Pioneer3dx** robot uses controller `predictive_stress`.
   - The **Supervisor** responsible for the dog and pedestrian uses controller `crowd_scattered_42`.
   - The Pioneer starts at approximately **X = −4.0 m, Y = 0.0 m**, with its Z position adjusted to the surface of the beach terrain. This starting position matters because the moving obstacles follow time-dependent paths.
5. Choose **Simulation → Reset** to restart from the saved initial configuration, then click **Play (▶)**.
6. Open the **Webots Console** to monitor obstacle detections, avoidance states, dynamic replans, and the final navigation result.

At startup, the console should contain messages similar to:

```text
PREDICTIVE STRESS + DYNAMIC REPLAN + LANE HOLD v2 ACTIVE
SCATTERED MOTION ACTIVE seed=42: dog and human move diagonally
```

During navigation, look for the progression through the controller states:

```text
TRACK -> SHIFT -> PASS -> RETURN -> TRACK
```

The robot can perform additional dynamic replans if a moving obstacle approaches while it is maneuvering.

A successful run ends with messages similar to:

```text
TRAJECTORY RECOVERED at progress=12.37m
PREDICTIVE NAVIGATION SUCCESS (COLLISIONS NOT VERIFIED): time=145.18s progress=13.00m offset=-0.01m
DYNAMIC REPLANS: 4
PREDICTIVE TRIAL RESULT: SUCCESS
```

*The values above are from one recorded successful trial; subsequent runs may differ if the world, actor timing, starting pose, or simulation settings change.*

## Project structure

```text
PredictiveAvoidance/
├── worlds/
│   └── scattered_arena_seed_42.wbt       # Main seeded world / beach world, unless renamed
├── controllers/
│   ├── predictive_stress/                 # Final system (required)
│   │   ├── predictive_stress.py
│   │   ├── neurofuzzy.py
│   │   ├── prediction_core.py
│   │   ├── side_motion.py
│   │   └── risk_model.json
│   ├── crowd_scattered_42/               # Moving dog + pedestrian (required)
│   │   └── crowd_scattered_42.py
│   ├── reactive_robot/                   # Optional reactive baseline
│   │   └── reactive_robot.py
│   └── predictive_robot/                 # Optional earlier predictive baseline
│       ├── predictive_robot.py
│       └── ...                           # Keep its required support files
├── training/                              # Optional offline training, if included
├── analysis/                              # Optional analysis scripts, if included
└── README.md
```

**Important:** The tree above shows the core logical layout. The actual submitted world may have a different filename and may include additional `protos/`, `textures/`, or `meshes/` folders. Keep any assets referenced by the world. Keep `risk_model.json` alongside `predictive_stress.py` and the three imported support modules.

## How the main controller works

The controller runs a local, sensor-driven avoidance strategy rather than a global map-based route planner.

| Component | Purpose |
|---|---|
| **Kinect range sensor** | Measures depth in front of the robot |
| **Sonar sensors** | Monitor nearby obstacles, including left/right proximity |
| **GPS and IMU** | Estimate movement, heading, and deviation from the starting route |
| **`neurofuzzy.py` + `risk_model.json`** | Evaluate learned frontal collision risk from distance and relative closing-rate features |
| **`prediction_core.py`** | Estimate temporal closing rate and time-to-contact indicators |
| **`side_motion.py`** | Estimate changes in side-sonar contact locations and potential crossing threats |
| **`predictive_stress.py`** | Select detours, slow down or steer for safety, dynamically replan, and return to the original path |

The avoidance states have the following meaning:

- **TRACK:** Follow the original forward route.
- **SHIFT:** Move laterally toward a selected avoidance lane.
- **PASS:** Continue forward while maintaining clearance from the obstacle.
- **RETURN:** Gradually return to the original route after the obstacle has been passed.

The dog and pedestrian follow repeatable, scripted trajectories driven by a **Webots Supervisor**. They are simulated moving obstacles, **not independent AI-controlled agents**. The Pioneer makes avoidance decisions using its own sensors; it does not read the Supervisor's ground-truth actor coordinates.

## Recorded result — final beach configuration

The following values were observed in a successful **seed 42** run of the final **Lane Hold v2** controller:

| Metric | Recorded result |
|---|---:|
| Navigation status | **SUCCESS** |
| Simulation completion time | **145.18 s** |
| Forward progress | **13.00 m** |
| Final lateral offset | **−0.01 m** |
| Dynamic replans | **4** |
| Collision count | **Not automatically verified** |

The controller reports success when it reaches the required forward progress **and** returns sufficiently close to the original path. A success message **does not prove a collision-free trajectory**; the simulation also logs near-contact warnings. Physical collisions should be checked separately (visually or through explicit Webots contact monitoring).

The controller writes time-series measurements to:

```text
controllers/predictive_stress/predictive_trial_latest.csv
```

This CSV contains information including time, navigation state, action, progress, lateral offset, front depth, side-sonar ranges, estimated closing speed, time-to-contact, and learned risk. **Each new run overwrites this file**, so copy it before starting another trial if you want to preserve the prior result.

## Optional: compare the three approaches

The repository may also contain two earlier controllers retained as comparison baselines:

| Controller | Comparison role |
|---|---|
| `reactive_robot` | Earlier reactive obstacle-avoidance baseline |
| `predictive_robot` | Earlier predictive controller |
| `predictive_stress` | Final system with dynamic replanning and lane recovery |

To try a baseline, save a **separate copy of the world** and change only the Pioneer3dx `controller` field in that copy to `reactive_robot` or `predictive_robot`. The Supervisor should remain `crowd_scattered_42` if you want the same moving-agent script. Reset the simulation before every run.

**Comparison caveat:** Older controllers may have been developed for different world layouts, device configurations, or trial distances. Verify their compatibility before treating the results as a fair comparison. Do not interpret the recorded final-controller result above as a measured win over the baselines; matched baseline results must be collected separately.

## Troubleshooting

| Problem | What to check |
|---|---|
| **World opens, but robot does not move** | Webots is in Play mode; Pioneer3dx `controller` is `predictive_stress`; Python 3 is configured correctly |
| **Controller cannot start or raises `ModuleNotFoundError`** | The `prediction_core.py`, `neurofuzzy.py`, and `side_motion.py` files are beside `predictive_stress.py`; Python is launching through Webots |
| **`risk_model.json` missing** | Restore `controllers/predictive_stress/risk_model.json`; it is needed at runtime |
| **Dog or pedestrian is stationary** | Check that the Supervisor is assigned `crowd_scattered_42` and its Python controller is present |
| **Different behavior or early collision** | Reset fully; check the robot's **starting X = −4.0 m**, the intended saved world, and the moving-actor controller |
| **Trees or terrain missing** | Restore referenced Webots PROTOs and any included project assets; check external asset loading |
| **CSV not created** | Check that `controllers/predictive_stress/` is writable and inspect the Webots Console for a logging error |

## Notes on reproducibility and limitations

- The confirmed project configuration uses **Webots R2025a** and Python 3. Other Webots versions have not been validated for this submission.
- The included model is **already trained**; re-training is not required to run the main demonstration. The online inference modules use the Python standard library and Webots controller API. Training scripts, if included, may require separate packages such as NumPy.
- The frontal neuro-fuzzy model was trained using **synthetically generated approach scenarios**, so synthetic model accuracy should not be confused with real/simulated navigation success rate.
- Sonar measurements are approximate and do not identify the object that produced each reading; a side-contact velocity estimate is not guaranteed to equal the actual obstacle's velocity.
- The route planner is **local**: it detours around obstacles and attempts to return to its initial forward path. It is not full-map pathfinding or semantic object recognition.
- A controller-reported `SUCCESS` is a **navigation-goal result**, not a verified zero-collision guarantee.

## Reference and software

- [Cyberbotics Webots — official release R2025a](https://github.com/cyberbotics/webots/releases/tag/R2025a)
- [Cyberbotics Webots documentation](https://cyberbotics.com/doc/guide/index)
- A. Pandey, A. K. Kashyap, D. R. Parhi, and B. K. Patle, “Autonomous mobile robot navigation between static and dynamic obstacles using multiple ANFIS architecture,” *World Journal of Engineering*, 16(2), 275–286, 2019. DOI: [10.1108/WJE-03-2018-0092](https://doi.org/10.1108/WJE-03-2018-0092). This paper informed the project; the implementation is a simplified, distinct design rather than a reproduction of the paper's complete multiple-ANFIS architecture.
