
"""Pioneer 3-DX reactive avoidance and trajectory-recovery experiment.

Webots R2025a / Python.
Reactive baseline, not a predictive controller.
Trial completion requires returning to the original trajectory.
"""

from controller import Robot
import math

robot = Robot()
timestep = int(robot.getBasicTimeStep())

# --------------------------------------------------
# MOTORS
# --------------------------------------------------

left_motor = robot.getDevice("left wheel")
right_motor = robot.getDevice("right wheel")

left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))

left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

max_speed = min(
    left_motor.getMaxVelocity(),
    right_motor.getMaxVelocity()
)

# --------------------------------------------------
# SENSORS
# --------------------------------------------------

camera = robot.getDevice("kinect color")
depth = robot.getDevice("kinect range")
gps = robot.getDevice("gps")
imu = robot.getDevice("imu")

camera.enable(timestep)
depth.enable(timestep)
gps.enable(timestep)
imu.enable(timestep)

sonars = []

for i in range(16):
    sonar = robot.getDevice(f"so{i}")
    sonar.enable(timestep)
    sonars.append(sonar)

# --------------------------------------------------
# NAVIGATION SETTINGS
# --------------------------------------------------

FORWARD_SPEED = 2.0
DETOUR_SPEED = 1.3

SAFE_DISTANCE = 1.40
FRONT_EMERGENCY = 0.55

DETOUR_CLEARANCE = 1.10
PASS_MARGIN = 0.80

LATERAL_GAIN = 1.5
HEADING_GAIN = 3.0
MAX_STEERING = 2.0

# --------------------------------------------------
# SIDE OBSTACLE SETTINGS
# --------------------------------------------------

SIDE_WARNING = 1.10
SIDE_CRITICAL = 0.45
SIDE_RELEASE_DISTANCE = 1.35

MIN_ESCAPE_SECONDS = 1.1
CLEAR_STEPS_TO_RELEASE = 10

# --------------------------------------------------
# TRIAL SETTINGS
# --------------------------------------------------

TRIAL_DISTANCE_M = 5.0

# Stop unsuccessful experiments after 7 m
MAX_TRIAL_DISTANCE_M = 7.0

# Required accuracy to complete the trial
RECOVERY_OFFSET_TOLERANCE = 0.30
RECOVERY_HEADING_TOLERANCE = 0.12

# Stall detection
STALLED_SECONDS = 3.0
STALL_MIN_TRANSLATION_M = 0.06
STALL_MIN_ROTATION_RAD = 0.15

# --------------------------------------------------
# NAVIGATION STATE
# --------------------------------------------------

state = "TRACK"

detour_side = 1
target_offset = 0.0
obstacle_position = 0.0

count = 0

# +1 = escape RIGHT
# -1 = escape LEFT
#  0 = no active side escape

escape_direction = 0
escape_started = 0.0
escape_clear_steps = 0

# --------------------------------------------------
# UTILITY FUNCTIONS
# --------------------------------------------------

def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def wrap_angle(angle):
    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )


def set_motors(left, right):

    left_motor.setVelocity(
        clamp(left, -max_speed, max_speed)
    )

    right_motor.setVelocity(
        clamp(right, -max_speed, max_speed)
    )


# --------------------------------------------------
# KINECT DEPTH PROCESSING
# --------------------------------------------------

def closest_distance(image, width, height, x1, x2):

    nearest = float("inf")

    for y in range(height // 3, 2 * height // 3, 2):

        for x in range(x1, x2, 2):

            distance = image[y * width + x]

            if math.isfinite(distance) and distance > 0:
                nearest = min(nearest, distance)

    return nearest


def read_environment():

    image = depth.getRangeImage()

    width = depth.getWidth()
    height = depth.getHeight()

    left = closest_distance(
        image, width, height,
        0, width // 3
    )

    center = closest_distance(
        image, width, height,
        width // 3, 2 * width // 3
    )

    right = closest_distance(
        image, width, height,
        2 * width // 3, width
    )

    return left, center, right


# --------------------------------------------------
# SONAR DISTANCE CONVERSION
# --------------------------------------------------

def sonar_distance(sensor):

    reading = sensor.getValue()
    table = sensor.getLookupTable()

    if not table or not math.isfinite(reading):
        return float("inf")

    if isinstance(table[0], (list, tuple)):

        points = [
            (float(p[0]), float(p[1]))
            for p in table
        ]

    else:

        points = [
            (
                float(table[i]),
                float(table[i + 1])
            )
            for i in range(0, len(table), 3)
        ]

    for (d0, v0), (d1, v1) in zip(
        points, points[1:]
    ):

        if min(v0, v1) <= reading <= max(v0, v1):

            if abs(v1 - v0) < 1e-9:
                return min(d0, d1)

            return (
                d0 + (d1 - d0)
                * (reading - v0)
                / (v1 - v0)
            )

    return min(
        points,
        key=lambda p: abs(p[1] - reading)
    )[0]


# --------------------------------------------------
# INITIAL POSITION AND ORIENTATION
# --------------------------------------------------

if robot.step(timestep) == -1:
    raise SystemExit

start_x, start_y = gps.getValues()[:2]
start_heading = imu.getRollPitchYaw()[2]

# Coordinate convention used in our world
forward_x = math.cos(start_heading)
forward_y = math.sin(start_heading)

right_x = math.sin(start_heading)
right_y = -math.cos(start_heading)

# --------------------------------------------------
# STALL MONITORING
# --------------------------------------------------

last_motion_x = start_x
last_motion_y = start_y

last_motion_heading = start_heading
last_motion_time = robot.getTime()

print(
    "TRAJECTORY RECOVERY + RGB + SIDE ESCAPE "
    "+ CORRECT TRIAL FINISH ACTIVE"
)

# --------------------------------------------------
# MAIN SIMULATION LOOP
# --------------------------------------------------

while robot.step(timestep) != -1:

    # ----------------------------------------------
    # READ ENVIRONMENT AND POSITION
    # ----------------------------------------------

    left, center, right = read_environment()

    x, y = gps.getValues()[:2]
    heading = imu.getRollPitchYaw()[2]

    now = robot.getTime()

    dx = x - start_x
    dy = y - start_y

    progress = (
        dx * forward_x
        + dy * forward_y
    )

    offset = (
        dx * right_x
        + dy * right_y
    )

    heading_from_start = abs(
        wrap_angle(start_heading - heading)
    )

    left_side = min(
        sonar_distance(sonars[i])
        for i in (6, 7)
    )

    right_side = min(
        sonar_distance(sonars[i])
        for i in (0, 1)
    )

    # ----------------------------------------------
    # SUCCESSFUL TRIAL COMPLETION
    # ----------------------------------------------

    # Reaching 5m is NOT enough.
    # The robot must recover its original path.

    if (
        progress >= TRIAL_DISTANCE_M
        and state == "TRACK"
        and escape_direction == 0
        and center >= SAFE_DISTANCE
        and left_side >= SIDE_WARNING
        and right_side >= SIDE_WARNING
        and abs(offset) < RECOVERY_OFFSET_TOLERANCE
        and heading_from_start < RECOVERY_HEADING_TOLERANCE
    ):

        set_motors(0.0, 0.0)

        print(
            f"TRIAL FINISHED (SUCCESS): "
            f"progress={progress:.2f}m "
            f"offset={offset:.2f}m "
            f"state={state} "
            f"heading_error={heading_from_start:.2f}rad"
        )

        break

    # ----------------------------------------------
    # MAXIMUM TRIAL DISTANCE
    # ----------------------------------------------

    # Stop if the robot travels too far without
    # successfully recovering its trajectory.

    if progress >= MAX_TRIAL_DISTANCE_M:

        set_motors(0.0, 0.0)

        print(
            f"TRIAL FAILED (RECOVERY INCOMPLETE): "
            f"progress={progress:.2f}m "
            f"offset={offset:.2f}m "
            f"state={state} "
            f"escape={escape_direction}"
        )

        break

    # ----------------------------------------------
    # STALL DETECTION
    # ----------------------------------------------

    moved = (
        math.hypot(
            x - last_motion_x,
            y - last_motion_y
        ) >= STALL_MIN_TRANSLATION_M
    )

    rotated = (
        abs(
            wrap_angle(
                heading - last_motion_heading
            )
        ) >= STALL_MIN_ROTATION_RAD
    )

    if moved or rotated:

        last_motion_x = x
        last_motion_y = y

        last_motion_heading = heading
        last_motion_time = now

    elif now - last_motion_time >= STALLED_SECONDS:

        set_motors(0.0, 0.0)

        print(
            f"TRIAL STOPPED (STALLED): "
            f"progress={progress:.2f}m "
            f"offset={offset:.2f}m "
            f"heading={heading:.2f}rad"
        )

        break

    # ----------------------------------------------
    # ACTIVATE SIDE ESCAPE
    # ----------------------------------------------

    if (
        escape_direction == 0
        and min(left_side, right_side) < SIDE_WARNING
    ):

        escape_direction = (
            1 if left_side <= right_side else -1
        )

        escape_started = now
        escape_clear_steps = 0

        detour_side = escape_direction

        target_offset = (
            offset + detour_side * DETOUR_CLEARANCE
        )

        obstacle_position = max(
            obstacle_position,
            progress + SAFE_DISTANCE
        )

        state = "DETOUR"

    # ----------------------------------------------
    # MAINTAIN SIDE ESCAPE
    # ----------------------------------------------

    if escape_direction != 0:

        escape_clear = (
            left_side > SIDE_RELEASE_DISTANCE
            and right_side > SIDE_RELEASE_DISTANCE
            and center > SAFE_DISTANCE
        )

        if escape_clear:
            escape_clear_steps += 1
        else:
            escape_clear_steps = 0

        if (
            now - escape_started >= MIN_ESCAPE_SECONDS
            and escape_clear_steps >= CLEAR_STEPS_TO_RELEASE
        ):

            escape_direction = 0
            escape_clear_steps = 0

    # ----------------------------------------------
    # TRACK / DETOUR / RETURN
    # ----------------------------------------------

    if state == "TRACK" and center < SAFE_DISTANCE:

        detour_side = 1 if right > left else -1

        target_offset = (
            offset + detour_side * DETOUR_CLEARANCE
        )

        obstacle_position = progress + center

        state = "DETOUR"

    elif state == "DETOUR":

        if center < SAFE_DISTANCE:

            obstacle_position = max(
                obstacle_position,
                progress + center
            )

        if (
            escape_direction == 0
            and progress > obstacle_position + PASS_MARGIN
            and center > SAFE_DISTANCE
        ):

            state = "RETURN"

    elif state == "RETURN":

        if center < SAFE_DISTANCE:

            detour_side = 1 if right > left else -1

            target_offset = (
                offset + detour_side * DETOUR_CLEARANCE
            )

            obstacle_position = progress + center

            state = "DETOUR"

        elif (
            abs(offset) < 0.12
            and heading_from_start < 0.12
        ):

            state = "TRACK"

    # ----------------------------------------------
    # TRAJECTORY CONTROL
    # ----------------------------------------------

    if state in ("TRACK", "RETURN"):
        desired_offset = 0.0
    else:
        desired_offset = target_offset

    lateral_error = desired_offset - offset

    desired_heading = (
        start_heading
        - math.atan(LATERAL_GAIN * lateral_error)
    )

    heading_error = wrap_angle(
        desired_heading - heading
    )

    correction = clamp(
        HEADING_GAIN * heading_error,
        -MAX_STEERING,
        MAX_STEERING
    )

    speed = (
        FORWARD_SPEED
        if state == "TRACK"
        else DETOUR_SPEED
    )

    action = state

    # ----------------------------------------------
    # PRIORITY 1: FRONT EMERGENCY
    # ----------------------------------------------

    if center < FRONT_EMERGENCY:

        speed = 0.0

        turn = (
            escape_direction
            if escape_direction != 0
            else detour_side
        )

        correction = -turn * 1.0

        action = "FRONT EMERGENCY ROTATE"

    # ----------------------------------------------
    # PRIORITY 2: BOTH SIDES BLOCKED
    # ----------------------------------------------

    elif (
        left_side < SIDE_CRITICAL
        and right_side < SIDE_CRITICAL
    ):

        speed = 0.0
        correction = 0.0

        action = "BOTH SIDES BLOCKED"

    # ----------------------------------------------
    # PRIORITY 3: SIDE ESCAPE
    # ----------------------------------------------

    elif escape_direction != 0:

        threatened_range = (
            left_side
            if escape_direction == 1
            else right_side
        )

        if threatened_range < SIDE_CRITICAL:

            speed = 0.0
            steering = 0.85

        elif threatened_range < SIDE_WARNING:

            speed = min(speed, 0.45)
            steering = 0.75

        else:

            speed = min(speed, 0.65)
            steering = 0.55

        correction = -escape_direction * steering

        action = (
            "ESCAPE RIGHT"
            if escape_direction == 1
            else "ESCAPE LEFT"
        )

    # ----------------------------------------------
    # APPLY MOTOR COMMANDS
    # ----------------------------------------------

    set_motors(
        speed - correction,
        speed + correction
    )

    # ----------------------------------------------
    # DEBUG INFORMATION
    # ----------------------------------------------

    count += 1

    if count % 20 == 0:

        print(
            f"State={state} "
            f"Action={action} "
            f"Offset={offset:.2f}m "
            f"Front={center:.2f}m "
            f"Left={left_side:.2f}m "
            f"Right={right_side:.2f}m "
            f"Escape={escape_direction} "
            f"HeadingError={heading_error:.2f} "
            f"Progress={progress:.2f}m"
        )

# --------------------------------------------------
# STOP ROBOT
# --------------------------------------------------

set_motors(0.0, 0.0)
