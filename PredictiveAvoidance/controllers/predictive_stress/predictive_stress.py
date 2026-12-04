"""Pioneer 3-DX: trained neuro-fuzzy risk + committed-detour navigation.

Webots R2025a. Combined static + dynamic arena experimental revision.
The trained model and side tracker are unchanged. An obstacle found
during RETURN preserves any already-clear lateral lane instead of moving inward.

Navigation is based on the initial straight-line course, NOT a goal planner.
A finite front depth may be an unrelated surface; depth inf is UNKNOWN, not
proof of open space. No obstacle identity / full 2-D motion prediction.

No collision-free guarantee.
"""

import csv
import math
from pathlib import Path
from controller import Robot
from prediction_core import TemporalRiskEstimator
from neurofuzzy import NeuroFuzzyRisk
from side_motion import SideMotionTracker

robot = Robot()
timestep = int(robot.getBasicTimeStep())
left_motor = robot.getDevice("left wheel")
right_motor = robot.getDevice("right wheel")
for motor in (left_motor, right_motor):
    motor.setPosition(float("inf"))
    motor.setVelocity(0.0)
max_speed = min(left_motor.getMaxVelocity(), right_motor.getMaxVelocity())

camera = robot.getDevice("kinect color")
depth = robot.getDevice("kinect range")
gps = robot.getDevice("gps")
imu = robot.getDevice("imu")
for sensor in (camera, depth, gps, imu):
    sensor.enable(timestep)

sonars = []
for index in range(16):
    sensor = robot.getDevice("so%d" % index)
    sensor.enable(timestep)
    sonars.append(sensor)

# Experimental controller settings, NOT preprogrammed route coordinates.
FORWARD_SPEED = 2.0
DETOUR_SPEED = 1.45
DETECTION_DISTANCE = 2.05 
FRONT_EMERGENCY = 0.50
RETURN_CLEARANCE = 1.55
DETOUR_CLEARANCE = 1.20   # Desired lateral displacement around one box
MIN_SHIFT_COMPLETION = 0.10  # Require near-full lateral clearance before PASS
RETURN_LOOKAHEAD = 3.0    
SAME_SIDE_CLEARANCE = 0.45  # Physical sonar clearance to keep current lane
PASS_EXPANSION_DEPTH = 0.95  # Late backup if the committed lane still faces a box
PASS_EXPANSION_STEP = 0.45
MAX_LANE_OFFSET = 1.80
PASS_MARGIN = 0.80        # Forward margin past estimated front face
SIDE_WARNING = 0.75
SIDE_CRITICAL = 0.28
# Additional conservative side-crossing safety
SIDE_LOOKAHEAD_DISTANCE = 2.35
SIDE_CLOSE_DISTANCE = 1.15
SIDE_CLOSING_THRESHOLD = 0.12  # m/s, range-rate magnitude
SIDE_SAMPLE_INTERVAL = 0.20   # seconds
LATERAL_GAIN = 1.7
HEADING_GAIN = 3.0
MAX_STEERING = 2.0
TRIAL_DISTANCE_M = 13.0 # Combined arena: must pass BOTH obstacles
MAX_TRIAL_DISTANCE_M = 16.0 
MAX_TRIAL_SECONDS = 270.0 
STALLED_SECONDS = 6.0
PROGRESS_WATCHDOG_SECONDS = 22.0
# Experimental dynamic multi-actor response. Does not change the trained model.
DYNAMIC_REPLAN_RANGE = 1.90
DYNAMIC_APPROACH_MPS = 0.09
DYNAMIC_REPLAN_COOLDOWN = 1.80
DYNAMIC_ESCAPE_STEP = 0.85
DYNAMIC_MAX_OFFSET = 2.60
DYNAMIC_CLEAR_SIDE = 1.05
DYNAMIC_FORWARD_CLEAR = 1.0


def clip(value, low, high):
    return max(low, min(high, value))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def sequential_lane_target(direction, min_clearance, offset, prior_target, preserve):
    """Preserve a clear, already-reached lane when another obstacle appears.

    Offsets are absolute relative to the ORIGINAL route. Never shrink a safe
    existing lane toward the new obstacle during RETURN just because the base
    detour width is smaller. If the side changes, do not preserve that lane.
    """
    magnitude = min_clearance
    if preserve:
        if direction * offset > 0:
            magnitude = max(magnitude, abs(offset))
        if direction * prior_target > 0:
            magnitude = max(magnitude, abs(prior_target))
    return direction * min(DYNAMIC_MAX_OFFSET, magnitude)


def set_motors(left, right):
    left_motor.setVelocity(clip(left, -max_speed, max_speed))
    right_motor.setVelocity(clip(right, -max_speed, max_speed))


def nearest_depth(image, width, height, begin, end):
    smallest = float("inf")
    for y in range(height // 3, 2 * height // 3, 2):
        for x in range(begin, end, 2):
            d = image[y * width + x]
            if math.isfinite(d) and d > 0:
                smallest = min(smallest, d)
    return smallest


def depth_sectors():
    image = depth.getRangeImage()
    w = depth.getWidth()
    h = depth.getHeight()
    return (
        nearest_depth(image, w, h, 0, w // 3),
        nearest_depth(image, w, h, w // 3, 2 * w // 3),
        nearest_depth(image, w, h, 2 * w // 3, w),
    )


def sonar_meters(sensor):
    """Read one sonar through its lookup table; validate ranges in Webots."""
    value = sensor.getValue()
    table = sensor.getLookupTable()
    if not table or not math.isfinite(value):
        return float("inf")
    if isinstance(table[0], (tuple, list)):
        pts = [(float(p[0]), float(p[1])) for p in table]
    else:
        pts = [(float(table[i]), float(table[i + 1]))
               for i in range(0, len(table), 3)]
    for (d0, v0), (d1, v1) in zip(pts, pts[1:]):
        if min(v0, v1) <= value <= max(v0, v1):
            if abs(v1 - v0) < 1e-9:
                return min(d0, d1)
            return d0 + (d1 - d0) * (value - v0) / (v1 - v0)
    return min(pts, key=lambda p: abs(p[1] - value))[0]


if robot.step(timestep) == -1:
    raise SystemExit

start_time = robot.getTime()
start_x, start_y = gps.getValues()[:2]
start_yaw = imu.getRollPitchYaw()[2]
forward_x, forward_y = math.cos(start_yaw), math.sin(start_yaw)
right_x, right_y = math.sin(start_yaw), -math.cos(start_yaw)

model_folder = Path(__file__).resolve().parent
learned_model = NeuroFuzzyRisk(model_folder / "risk_model.json")
predictor = TemporalRiskEstimator(learned_model, sample_period=0.25)
side_tracker = SideMotionTracker()

# TRACK -> SHIFT -> PASS -> RETURN -> TRACK
state = "TRACK"
chosen_side = 0       # +1 right, -1 left, LOCKED during SHIFT/PASS
side_target = 0.0
obstacle_progress = -float("inf")
last_obstacle_time = -float("inf")
pass_expanded = False
count = 0
result = "INCOMPLETE"

last_motion = (start_x, start_y, start_yaw, start_time)
last_progress = (0.0, start_time)
# Sonar range-rate history for earlier lateral-threat warning.
side_sample_time = start_time
side_prev_left = float("inf")
side_prev_right = float("inf")
side_left_closing = 0.0
side_right_closing = 0.0
near_contact_reported = False
last_pose_v = (start_x, start_y, start_time)
ego_vx = ego_vy = 0.0
side_track_check_time = start_time
side_threats = []
last_dynamic_replan_t = -float("inf")
last_dynamic_replan_side = ""
dynamic_replans = 0

csv_file = None
writer = None
try:
    csv_file = (model_folder / "predictive_trial_latest.csv").open(
        "w", newline="", encoding="utf-8"
    )
    writer = csv.writer(csv_file)
    writer.writerow([
        "time_s", "state", "action", "progress_m", "lateral_offset_m",
        "heading_error_rad", "front_depth_m", "left_sonar_m", "right_sonar_m",
        "closing_speed_mps", "ego_forward_mps",
        "possible_obstacle_motion_mps", "ttc_s", "learned_risk",
        "side_threat", "side_tca_s", "side_dca_m", "side_inward_mps"
    ])
except OSError as exc:
    print("CSV logging disabled:", exc)

print("PREDICTIVE STRESS + DYNAMIC REPLAN + LANE HOLD v2 ACTIVE")

try:
    while robot.step(timestep) != -1:
        left, center, right = depth_sectors()
        x, y = gps.getValues()[:2]
        yaw = imu.getRollPitchYaw()[2]
        now = robot.getTime()
        elapsed = now - start_time
        dx, dy = x - start_x, y - start_y
        progress = dx * forward_x + dy * forward_y
        offset = dx * right_x + dy * right_y
        aligned = abs(wrap(start_yaw - yaw))

        # Verified against Webots Pioneer3dx.proto (R2025a):
        # so0/so1 are physically LEFT, so6/so7 physically RIGHT.
        sonar_samples = {i: sonar_meters(sonars[i]) for i in (0, 1, 6, 7)}
        left_side = min(sonar_samples[i] for i in (0, 1))
        right_side = min(sonar_samples[i] for i in (6, 7))

        obs = predictor.update(now, center, x, y, yaw)
        risk, ttc = obs.learned_risk, obs.ttc_s

        # Estimate the Pioneer's world-frame velocity over multiple steps.
        # This allows the lateral contact tracker to compensate for ego-motion.
        px0, py0, pt0 = last_pose_v
        if now - pt0 >= 0.24:
            dt_pose = now - pt0
            inst_vx = (x - px0) / dt_pose
            inst_vy = (y - py0) / dt_pose
            ego_vx = 0.5 * ego_vx + 0.5 * inst_vx
            ego_vy = 0.5 * ego_vy + 0.5 * inst_vy
            last_pose_v = (x, y, now)

        # Geometric, short-horizon side-motion tracking, not a retrained AI.
        if now - side_track_check_time >= 0.24:
            side_threats = side_tracker.update(
                now, x, y, yaw, sonar_samples, ego_vx, ego_vy,
            )
            side_track_check_time = now
        active_threats = [th for th in side_threats if th["alert"]]
        left_crossing_warning = any(th["side"] == "LEFT" for th in active_threats)
        right_crossing_warning = any(th["side"] == "RIGHT" for th in active_threats)
        closest_threat = min(active_threats, key=lambda th: th["distance"],
                             default=None)
        # Model output changes the depth at which a detour is initiated.
        trigger = DETECTION_DISTANCE + 0.65 * risk
        obstacle_ahead = (math.isfinite(center) and
                          (center < trigger or
                           (state == "RETURN" and center < RETURN_LOOKAHEAD)))

        # Trial success requires actual return, not just enough distance.
        clear_sides = min(left_side, right_side) > SIDE_WARNING
        if (progress >= TRIAL_DISTANCE_M and state == "TRACK"
                and abs(offset) < 0.30 and aligned < 0.12
                and not obstacle_ahead and clear_sides):
            result = "SUCCESS"
            print("PREDICTIVE NAVIGATION SUCCESS (COLLISIONS NOT VERIFIED): "
                  "time=%.2fs progress=%.2fm offset=%.2fm" %
                  (elapsed, progress, offset))
            break
        if progress >= MAX_TRIAL_DISTANCE_M:
            result = "RECOVERY_INCOMPLETE"
            print("PREDICTIVE TRIAL FAILED: max distance, progress=%.2fm offset=%.2fm" %
                  (progress, offset))
            break
        if elapsed >= MAX_TRIAL_SECONDS:
            result = "TIMEOUT"
            print("PREDICTIVE TRIAL FAILED: time limit reached")
            break

        mx, my, mh, mt = last_motion
        if math.hypot(x - mx, y - my) >= 0.06 or abs(wrap(yaw - mh)) >= 0.15:
            last_motion = x, y, yaw, now
        elif now - mt > STALLED_SECONDS:
            result = "STALLED"
            print("PREDICTIVE TRIAL FAILED: no movement at progress=%.2fm" % progress)
            break

        reference_progress, reference_t = last_progress
        if progress > reference_progress + 0.25:
            last_progress = progress, now
        elif now - reference_t > PROGRESS_WATCHDOG_SECONDS:
            result = "NO_FORWARD_PROGRESS"
            print("PREDICTIVE TRIAL FAILED: no forward progress for %.0fs" %
                  PROGRESS_WATCHDOG_SECONDS)
            break

        # This is a proximity alert, NOT a physical-contact measurement.
        near_contact = min(center, left_side, right_side) < 0.30
        if near_contact and not near_contact_reported:
            print("NEAR-CONTACT WARNING: t=%.2f front=%.2f left=%.2f right=%.2f" %
                  (elapsed, center, left_side, right_side))
        near_contact_reported = near_contact

        # -----------------------------------------------------------
        # SINGLE COMMITTED DETOUR: choose once; never switch mid-pass.
        # -----------------------------------------------------------
        if state in ("TRACK", "RETURN") and (
                obstacle_ahead or left_crossing_warning or right_crossing_warning):
            # Snapshot the existing detour BEFORE overwriting chosen_side.
            prior_side = chosen_side if state == "RETURN" else 0
            prior_target = side_target
            # Commit away from a single threatening side before it crosses
            # into the center camera sector. Otherwise use front clearance.
            if left_crossing_warning and not right_crossing_warning:
                chosen_side = 1  # away from physical left: right
                threat = "MOVING_LEFT_SIDE"
            elif right_crossing_warning and not left_crossing_warning:
                chosen_side = -1  # away from physical right: left
                threat = "MOVING_RIGHT_SIDE"
            else:
                free_left = min(left, left_side)
                free_right = min(right, right_side)
                # During RETURN, our own earlier LEFT/RIGHT lane is a known
                # reachable corridor. Center-image sectors can see a box at
                # an angle and should NOT undo this lane choice on a tie.
                # Only a truly close physical sonar contact on that side
                # justifies selecting a different side for the next detour.
                previous_side = chosen_side if state == "RETURN" else 0
                same_side_sonar = (right_side if previous_side == 1
                                   else left_side)
                if (previous_side != 0
                        and same_side_sonar >= SAME_SIDE_CLEARANCE):
                    chosen_side = previous_side
                    threat = "FRONT_KEEP_SIDE_EARLY"
                else:
                    # A blocked previous side should not be forced. This
                    # fallback is sensor-based and not obstacle-ID aware.
                    chosen_side = 1 if free_right >= free_left else -1
                    threat = "FRONT_NEW_SIDE"
            # Offset is measured from the ORIGINAL route, not from the
            # position at which this detour happened to start. The previous
            # formula offset + side*1.2 produced only +0.76m on a second
            # detour that began at -0.44m, which was not enough clearance.
            preserve_lane = (state == "RETURN" and prior_side != 0
                             and chosen_side == prior_side
                             and ((right_side if prior_side == 1 else left_side)
                                  >= SAME_SIDE_CLEARANCE))
            min_clearance = DETOUR_CLEARANCE + 0.25 * risk
            side_target = sequential_lane_target(
                chosen_side, min_clearance, offset, prior_target, preserve_lane)
            if preserve_lane and abs(side_target) > min_clearance + 0.12:
                print("SEQUENTIAL LANE HOLD: t=%.2f previous=%.2f current=%.2f "
                      "target=%.2f" % (elapsed, prior_target, offset, side_target))
            # Side sonar range is not forward distance: use a conservative
            # buffer ahead, instead of pretending it gives obstacle x.
            # Estimate forward obstacle position from observed SONAR contact
            # rather than assuming every side obstacle is 2 m ahead.
            if closest_threat is not None:
                obs_dx = closest_threat["x"] - start_x
                obs_dy = closest_threat["y"] - start_y
                measured_progress = obs_dx * forward_x + obs_dy * forward_y
                obstacle_progress = max(progress + 0.40, measured_progress + 0.30)
            else:
                obstacle_progress = progress + center

            last_obstacle_time = now
            pass_expanded = False
            state = "SHIFT"
            if closest_threat is not None:
                print("SIDE MOTION: side=%s beam=so%d range=%.2fm "
                      "inward=%.2fm/s closest_approach=%.2fm in %.2fs" %
                      (closest_threat["side"], closest_threat["beam"],
                       closest_threat["distance"], closest_threat["inward_mps"],
                       closest_threat["dca_m"], closest_threat["tca_s"]))
            print("DETOUR START: threat=%s side=%s target_offset=%.2f obstacle_at=%.2f "
                  "left=%.2f right=%.2f learned_risk=%.2f" %
                  (threat, "RIGHT" if chosen_side == 1 else "LEFT",
                   side_target, obstacle_progress, left_side, right_side, risk))

        # -----------------------------------------------------------
        # INTERRUPT AN OLD DETOUR WHEN A NEW MOVING ACTOR APPROACHES.
        # In earlier stress runs PASS stayed locked while the dog/human
        # entered the same lane from the side. This uses ONLY sonar-based
        # -----------------------------------------------------------
        # Important: tca=0 with inward=0 was being treated as movement.
        # This sometimes widened lanes in response to stationary geometry.
        moving_approaches = [
            th for th in active_threats
            if th["distance"] < DYNAMIC_REPLAN_RANGE
            and th["inward_mps"] > DYNAMIC_APPROACH_MPS
        ]
        if (state in ("SHIFT", "PASS", "RETURN") and moving_approaches
                and now - last_dynamic_replan_t >= DYNAMIC_REPLAN_COOLDOWN):
            th = min(moving_approaches, key=lambda o: o["distance"])
            escape_side = 1 if th["side"] == "LEFT" else -1
            safe_distance = right_side if escape_side == 1 else left_side
            # A different-side maneuver must have physical clearance;
            # when not clear, rely on the normal near-field safety response.
            if safe_distance > DYNAMIC_CLEAR_SIDE and (
                    state != "SHIFT" or escape_side != chosen_side
                    or abs(side_target) < DYNAMIC_MAX_OFFSET - 0.15):
                if escape_side == chosen_side:
                    lane_magnitude = max(abs(side_target), abs(offset)) + DYNAMIC_ESCAPE_STEP
                else:
                    lane_magnitude = max(1.15, abs(offset) + DYNAMIC_ESCAPE_STEP)
                next_target = escape_side * min(DYNAMIC_MAX_OFFSET, lane_magnitude)
                if abs(next_target - side_target) > 0.18:
                    print("DYNAMIC REPLAN: t=%.2f actor_side=%s range=%.2f inward=%.2f "
                          "old_lane=%.2f next_lane=%.2f state=%s" %
                          (elapsed, th["side"], th["distance"],
                           th["inward_mps"], side_target, next_target, state))
                    chosen_side = escape_side
                    side_target = next_target
                    # Update when the side contact is ahead; do not claim
                    # known actor identity/size from four sonar beams.
                    contact_dx = th["x"] - start_x
                    contact_dy = th["y"] - start_y
                    contact_progress = contact_dx*forward_x + contact_dy*forward_y
                    obstacle_progress = max(obstacle_progress, progress + .4,
                                            contact_progress + .3)
                    state = "SHIFT"
                    pass_expanded = False
                    last_dynamic_replan_t = now
                    last_dynamic_replan_side = th["side"]
                    dynamic_replans += 1

        if state == "SHIFT":
            # Update the estimated obstacle location only while facing
            # reasonably close to our starting heading.
            if (math.isfinite(center) and center < trigger
                    and aligned < 0.30):
                obstacle_progress = max(obstacle_progress, progress + center)
                last_obstacle_time = now
            if abs(offset - side_target) <= MIN_SHIFT_COMPLETION:
                state = "PASS"

        if state == "PASS":
            # Stay in the same offset lane until the obstacle is passed.
            if (math.isfinite(center) and center < trigger
                    and aligned < 0.30):
                obstacle_progress = max(obstacle_progress, progress + center)
                last_obstacle_time = now
            # Recovery contingency: a second box can still appear in front
            # while the robot is at the requested lane offset. If the side
            # sonar confirms extra space AWAY from the obstacle, widen that
            # lane ONCE instead of crawling forward into a collision.
            same_side_sonar = (right_side if chosen_side == 1 else left_side)
            if (not pass_expanded and chosen_side != 0
                    and math.isfinite(center)
                    and FRONT_EMERGENCY < center < PASS_EXPANSION_DEPTH
                    and same_side_sonar > 1.0
                    and abs(offset - side_target) < 0.20):
                expanded = chosen_side * min(
                    MAX_LANE_OFFSET,
                    max(abs(side_target), abs(offset)) + PASS_EXPANSION_STEP)
                if abs(expanded) > abs(side_target) + 0.10:
                    side_target = expanded
                    pass_expanded = True
                    state = "SHIFT"
                    print("PASS CLEARANCE EXPAND: front=%.2f lane=%.2f "
                          "direction=%s" %
                          (center, side_target,
                           "RIGHT" if chosen_side == 1 else "LEFT"))
            if (state == "PASS"
                    and progress >= obstacle_progress + PASS_MARGIN
                    and center > RETURN_CLEARANCE
                    and min(left_side, right_side) > 0.60):
                state = "RETURN"
                print("DETOUR PASSED: returning to original path")

        if state == "RETURN" and abs(offset) < 0.12 and aligned < 0.12:
            state = "TRACK"
            chosen_side = 0
            print("TRAJECTORY RECOVERED at progress=%.2fm" % progress)

        desired_offset = (side_target if state in ("SHIFT", "PASS") else 0.0)
        lateral_error = desired_offset - offset
        desired_heading = start_yaw - math.atan(LATERAL_GAIN * lateral_error)
        heading_error = wrap(desired_heading - yaw)
        correction = clip(HEADING_GAIN * heading_error,
                          -MAX_STEERING, MAX_STEERING)

        speed = FORWARD_SPEED if state == "TRACK" else DETOUR_SPEED
        # The learned model affects speed continuously, rather than just logs.
        speed *= max(0.38, 1.0 - 0.62 * risk)
        action = state

        # Reduce forward velocity when a moving SIDE target is forecast to
        # intersect our local course. Unlike yielding for a whole crossing,
        # the Pioneer keeps turning and progressing where safely possible.
        # Very near predicted contact: brake briefly while steering away.
        if closest_threat is not None:
            side_eta = closest_threat["tca_s"]
            if side_eta < 2.0 and closest_threat["dca_m"] < 0.85:
                speed = min(speed, 0.38)
                action = "SIDE_PREDICTIVE_BRAKE"
            elif closest_threat["inward_mps"] > 0.15:
                speed = min(speed, 0.75)
                action = "SIDE_PREDICTIVE_SLOW"

        # A braking-only response previously trapped the Pioneer near
        # the periodic pedestrians, allowing their collider to catch it.
        # If the front corridor is open AND we have room away from the
        # approaching side, continue the evasive turn with some translation.
        if closest_threat is not None and closest_threat["inward_mps"] > DYNAMIC_APPROACH_MPS:
            away = 1 if closest_threat["side"] == "LEFT" else -1
            free_away = right_side if away == 1 else left_side
            if (away == chosen_side and free_away > DYNAMIC_CLEAR_SIDE
                    and center > DYNAMIC_FORWARD_CLEAR):
                speed = max(speed, 1.05)
                action = "DYNAMIC_EVASION"

        # First rotate toward the selected detour angle instead of
        # approaching the obstacle while pointing the wrong way.
        if state == "SHIFT" and abs(heading_error) > 0.65:
            speed = min(speed, 0.38)
            action = "ALIGN_%s" % ("RIGHT" if chosen_side == 1 else "LEFT")

        # Warn earlier as the depth decreases; this remains reactive safety.
        if math.isfinite(center) and center < 1.05:
            speed = min(speed, 0.35)

        # Critical frontal depth: rotate in the *committed* direction.
        # No spontaneous left/right flip caused by alternating sonar echoes.
        if center < FRONT_EMERGENCY:
            speed = 0.0
            direction = chosen_side if chosen_side != 0 else 1
            correction = -direction * 1.15
            action = "FRONT_SAFETY_TURN_%s" % (
                "RIGHT" if direction == 1 else "LEFT"
            )
        elif left_side < SIDE_CRITICAL and right_side < SIDE_CRITICAL:
            speed = 0.0
            correction = 0.0
            action = "SIDES_BLOCKED"
        elif left_side < SIDE_CRITICAL:
            # If the path ahead and escape-side lane are open, clear the
            # contact zone instead of freezing at 0.18 wheel rad/s.
            if right_side > DYNAMIC_CLEAR_SIDE and center > DYNAMIC_FORWARD_CLEAR:
                speed = max(speed, 1.1)
                correction = min(correction, -0.70)
                action = "SIDE_ESCAPE_RIGHT"
            else:
                speed = min(speed, 0.18)
                correction = min(correction, -0.65)
                action = "LEFT_CLEARANCE"
        elif right_side < SIDE_CRITICAL:
            if left_side > DYNAMIC_CLEAR_SIDE and center > DYNAMIC_FORWARD_CLEAR:
                speed = max(speed, 1.1)
                correction = max(correction, 0.70)
                action = "SIDE_ESCAPE_LEFT"
            else:
                speed = min(speed, 0.18)
                correction = max(correction, 0.65)
                action = "RIGHT_CLEARANCE"
        elif min(left_side, right_side) < SIDE_WARNING:
            speed = min(speed, 0.6)
            action = "SIDE_CAUTION"

        set_motors(speed - correction, speed + correction)
        count += 1
        if writer is not None and count % 10 == 0:
            writer.writerow([
                round(elapsed, 3), state, action, round(progress, 3),
                round(offset, 3), round(heading_error, 3),
                round(center, 3), round(left_side, 3), round(right_side, 3),
                round(obs.closing_mps, 3), round(obs.ego_forward_mps, 3),
                round(obs.possible_obstacle_approach_mps, 3), round(ttc, 3),
                round(risk, 3),
                closest_threat["side"] if closest_threat else "",
                round(closest_threat["tca_s"], 3) if closest_threat else "",
                round(closest_threat["dca_m"], 3) if closest_threat else "",
                round(closest_threat["inward_mps"], 3) if closest_threat else ""
            ])
            if count % 100 == 0:
                csv_file.flush()
        if count % 20 == 0:
            side_msg = ("[%s beam=%d range=%.2f in=%.2f tca=%.2f]" %
                        (closest_threat["side"], closest_threat["beam"],
                         closest_threat["distance"],
                         closest_threat["inward_mps"],
                         closest_threat["tca_s"])) if closest_threat else "[none]"
            print("AI t=%.1f State=%s Action=%s Progress=%.2f Offset=%.2f "
                  "Front=%.2f Risk=%.2f TTC=%.2f Side=%+d Threat=%s" %
                  (elapsed, state, action, progress, offset, center,
                   risk, ttc, chosen_side, side_msg))
finally:
    set_motors(0.0, 0.0)
    if csv_file is not None:
        csv_file.close()
print("DYNAMIC REPLANS:", dynamic_replans)
print("PREDICTIVE TRIAL RESULT:", result)
