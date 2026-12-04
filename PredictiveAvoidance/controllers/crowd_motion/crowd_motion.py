"""Move a low-poly dog and a human across the Pioneer's course in Webots R2025a.

Uses deterministic periodic motion of two Solid objects via Supervisor. Actors
are non-physics kinematic colliders; this is not natural walking physics.
"""
import math
from controller import Supervisor

robot = Supervisor()
step_ms = int(robot.getBasicTimeStep())
dog = robot.getFromDef('DOG_CROSSER')
human = robot.getFromDef('HUMAN_CROSSER')
if dog is None or human is None:
    raise RuntimeError('Expected DOG_CROSSER and HUMAN_CROSSER in stress_arena.wbt')

dog_t = dog.getField('translation')
human_t = human.getField('translation')
dog_rot = dog.getField('rotation')
human_rot = human.getField('rotation')

# Exact same height function used in build_stress_arena.py.
def terrain_height(x, y):
    a = max(0.0, min(1.0, (x + 0.5) / 2.5))
    smooth = a * a * (3.0 - 2.0 * a)
    wave = 0.025 * (math.sin(1.05 * x + 0.20 * y) ** 2)
    wave += 0.017 * (math.sin(0.73 * x - 1.37 * y) ** 2)
    swell = 0.008 * math.exp(-((x - 5.5) / 3.0) ** 2 - (y / 2.6) ** 2)
    return smooth * (wave + swell)

# Every moving entity has its own collision box as a child of its Solid node.
# Their times/paths are fixed before each trial; never access the Pioneer's pose.
DOG_X = -1.25
HUMAN_X = 4.05
DOG_PERIOD = 20.0
HUMAN_PERIOD = 26.0
# Both paths cross Y=0 and run along a perpendicular aisle.

def swing_limb(def_name, radians):
    limb = robot.getFromDef(def_name)
    if limb:
        limb.getField('rotation').setSFRotation([0, 1, 0, radians])

print('STRESS ARENA ACTIVE: dog + pedestrian moving independently; wavy physical terrain')
count = 0
while robot.step(step_ms) != -1:
    t = robot.getTime()
    phase_d = 2.0 * math.pi * t / DOG_PERIOD
    phase_h = 2.0 * math.pi * t / HUMAN_PERIOD
    # Dog starts on +Y, crosses to -Y and back; human the reverse.
    dog_y = 2.0 * math.cos(phase_d)
    human_y = -2.5 * math.cos(phase_h)
    dz = terrain_height(DOG_X, dog_y)
    hz = terrain_height(HUMAN_X, human_y)
    dog_t.setSFVec3f([DOG_X, dog_y, dz + 0.010])
    human_t.setSFVec3f([HUMAN_X, human_y, hz + 0.010])
    # Face direction of movement (do not rotate the collision boxes independently).
    dog_vy = -(2.0 * 2.0 * math.pi / DOG_PERIOD) * math.sin(phase_d)
    human_vy = (2.5 * 2.0 * math.pi / HUMAN_PERIOD) * math.sin(phase_h)
    dog_rot.setSFRotation([0.0, 0.0, 1.0, math.pi/2 if dog_vy >= 0 else -math.pi/2])
    human_rot.setSFRotation([0.0, 0.0, 1.0, math.pi/2 if human_vy >= 0 else -math.pi/2])
    # Simple geometric gait for visibility. This is not articulated biomechanics.
    gait_d = 0.22 * math.sin(2.7 * t)
    for name, mul in (('DOG_FRONT_LEFT_LEG',1),('DOG_FRONT_RIGHT_LEG',-1),
                      ('DOG_BACK_LEFT_LEG',-1),('DOG_BACK_RIGHT_LEG',1)):
        swing_limb(name, mul * gait_d)
    gait_h = 0.32 * math.sin(2.2 * t)
    for name, mul in (('HUMAN_LEFT_LEG',1),('HUMAN_RIGHT_LEG',-1),
                      ('HUMAN_LEFT_ARM',-1),('HUMAN_RIGHT_ARM',1)):
        swing_limb(name, mul * gait_h)
    count += 1
    if count % max(1, round(5.0 * 1000 / step_ms)) == 0:
        print('ACTORS t=%.1fs DOG y=%.2f HUMAN y=%.2f' % (t, dog_y, human_y))
