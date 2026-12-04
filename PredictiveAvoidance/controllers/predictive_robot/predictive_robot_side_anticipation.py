"""Pioneer 3-DX: trained neuro-fuzzy risk + committed-detour navigation.

Webots R2025a. Static-obstacle repair for the previous predictive prototype.
The trained model is unchanged; only motor decision policy is revised.

Navigation is based on the initial straight-line course, NOT a goal planner.
A finite front depth may be an unrelated surface; depth inf is UNKNOWN, not
proof of open space. No obstacle identity / full 2-D motion prediction.

No collision-free guarantee. Test static before moving boxes.
"""

import csv
import math
from pathlib import Path
from controller import Robot
from prediction_core import TemporalRiskEstimator
from neurofuzzy import NeuroFuzzyRisk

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
DETECTION_DISTANCE = 2.05  # Detect the box earlier than the old 1.4 m
FRONT_EMERGENCY = 0.50
RETURN_CLEARANCE = 1.55
DETOUR_CLEARANCE = 1.20   # Desired lateral displacement around one box
MIN_SHIFT_COMPLETION = 0.17
PASS_MARGIN = 0.80        # Forward margin past estimated front face
SIDE_WARNING = 0.75
SIDE_CRITICAL = 0.28
# Additional conservative side-crossing safety for the dynamic experiment.
# This is a rule-based sensor safeguard; the learned model is not retrained.
SIDE_LOOKAHEAD_DISTANCE = 1.80
SIDE_CLOSE_DISTANCE = 1.05
SIDE_CLOSING_THRESHOLD = 0.10  # m/s, range-rate magnitude
SIDE_SAMPLE_INTERVAL = 0.20   # seconds
LATERAL_GAIN = 1.7
HEADING_GAIN = 3.0
MAX_STEERING = 2.0
TRIAL_DISTANCE_M = 5.0
MAX_TRIAL_DISTANCE_M = 10.0
MAX_TRIAL_SECONDS = 110.0
STALLED_SECONDS = 6.0
PROGRESS_WATCHDOG_SECONDS = 22.0


def clip(value, low, high):
    return max(low, min(high, value))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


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

# TRACK -> SHIFT -> PASS -> RETURN -> TRACK
state = "TRACK"
chosen_side = 0       # +1 right, -1 left, LOCKED during SHIFT/PASS
side_target = 0.0
obstacle_progress = -float("inf")
last_obstacle_time = -float("inf")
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
        "possible_obstacle_motion_mps", "ttc_s", "learned_risk"
    ])
except OSError as exc:
    print("CSV logging disabled:", exc)

print("PREDICTIVE NEURO-FUZZY + LOCKED DETOUR CONTROLLER ACTIVE")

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

        # so6/so7 front-left; so0/so1 front-right on the Pioneer.
        left_side = min(sonar_meters(sonars[i]) for i in (6, 7))
        right_side = min(sonar_meters(sonars[i]) for i in (0, 1))

        obs = predictor.update(now, center, x, y, yaw)
        risk, ttc = obs.learned_risk, obs.ttc_s

        # Measure *relative* range change on each side. This includes
        # robot motion, so it is NOT a direct estimate of obstacle speed.
        if now - side_sample_time >= SIDE_SAMPLE_INTERVAL:
            dt_side = max(1e-3, now - side_sample_time)
            side_left_closing = (
                max(0.0, (side_prev_left - left_side) / dt_side)
                if math.isfinite(side_prev_left) and math.isfinite(left_side)
                else 0.0
            )
            side_right_closing = (
                max(0.0, (side_prev_right - right_side) / dt_side)
                if math.isfinite(side_prev_right) and math.isfinite(right_side)
                else 0.0
            )
            side_prev_left = left_side
            side_prev_right = right_side
            side_sample_time = now

        # A crossing obstacle may not yet appear in the center Kinect ROI.
        # Start steering from a side warning rather than waiting for a
        # 0.2 m frontal emergency, as happened in our previous run.
        left_crossing_warning = (
            left_side < SIDE_CLOSE_DISTANCE or
            (left_side < SIDE_LOOKAHEAD_DISTANCE and
             side_left_closing > SIDE_CLOSING_THRESHOLD)
        )
        right_crossing_warning = (
            right_side < SIDE_CLOSE_DISTANCE or
            (right_side < SIDE_LOOKAHEAD_DISTANCE and
             side_right_closing > SIDE_CLOSING_THRESHOLD)
        )

        # Model output changes the depth at which a detour is initiated.
        trigger = DETECTION_DISTANCE + 0.65 * risk
        obstacle_ahead = math.isfinite(center) and center < trigger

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
            # Commit away from a single threatening side before it crosses
            # into the center camera sector. Otherwise use front clearance.
            if left_crossing_warning and not right_crossing_warning:
                chosen_side = 1  # away from left: right
                threat = "LEFT_SIDE"
            elif right_crossing_warning and not left_crossing_warning:
                chosen_side = -1  # away from right: left
                threat = "RIGHT_SIDE"
            else:
                free_left = min(left, left_side)
                free_right = min(right, right_side)
                chosen_side = 1 if free_right >= free_left else -1
                threat = "FRONT_OR_BOTH"
            side_target = offset + chosen_side * (DETOUR_CLEARANCE + 0.25 * risk)
            # Side sonar range is not forward distance: use a conservative
            # buffer ahead, instead of pretending it gives obstacle x.
            obstacle_progress = (
                progress + center if obstacle_ahead
                else progress + DETECTION_DISTANCE
            )
            last_obstacle_time = now
            state = "SHIFT"
            print("DETOUR START: threat=%s side=%s target_offset=%.2f obstacle_at=%.2f "
                  "left=%.2f right=%.2f learned_risk=%.2f" %
                  (threat, "RIGHT" if chosen_side == 1 else "LEFT",
                   side_target, obstacle_progress, left_side, right_side, risk))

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
            if (progress >= obstacle_progress + PASS_MARGIN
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
            # Turn away from a left-side threat, but DO NOT change chosen_side.
            speed = min(speed, 0.18)
            correction = min(correction, -0.65)
            action = "LEFT_CLEARANCE"
        elif right_side < SIDE_CRITICAL:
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
                round(risk, 3)
            ])
            if count % 100 == 0:
                csv_file.flush()
        if count % 20 == 0:
            print("AI t=%.1f State=%s Action=%s Progress=%.2f Offset=%.2f "
                  "Front=%.2f Risk=%.2f TTC=%.2f Side=%+d" %
                  (elapsed, state, action, progress, offset, center,
                   risk, ttc, chosen_side))
finally:
    set_motors(0.0, 0.0)
    if csv_file is not None:
        csv_file.close()
print("PREDICTIVE TRIAL RESULT:", result)
