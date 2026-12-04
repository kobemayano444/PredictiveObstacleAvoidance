"""Deterministic diagonal dog / pedestrian trajectories for seeded stress trial.

Both kinematic actors have boundingObjects; a Supervisor directly translates
those bodies, so a moving actor can still push/contact the Pioneer. These are
non-cooperative synthetic motion patterns, NOT trained animal/human behavior.
"""
import math
from controller import Supervisor

sim = Supervisor()
timestep = int(sim.getBasicTimeStep())
dog = sim.getFromDef('DOG_CROSSER')
human = sim.getFromDef('HUMAN_CROSSER')
if dog is None or human is None:
    raise RuntimeError('DOG_CROSSER or HUMAN_CROSSER missing from world')

dog_t = dog.getField('translation')
human_t = human.getField('translation')
dog_rot = dog.getField('rotation')
human_rot = human.getField('rotation')
DOG_START = (-1.031, 1.767)
DOG_END = (-1.746, -1.516)
HUMAN_START = (4.366, -2.18)
HUMAN_END = (3.529, 2.141)
DOG_PERIOD = 21.1
HUMAN_PERIOD = 27.14
SEED = 42

def terrain_height(x, y):
    a = max(0.0, min(1.0, (x + 0.5) / 2.5))
    smooth = a*a*(3.0-2.0*a)
    wave=0.025*(math.sin(1.05*x+0.20*y)**2)
    wave+=0.017*(math.sin(0.73*x-1.37*y)**2)
    swell=0.008*math.exp(-((x-5.5)/3.0)**2-(y/2.6)**2)
    return smooth*(wave+swell)

def swing_limb(name, angle):
    node=sim.getFromDef(name)
    if node:
        node.getField('rotation').setSFRotation([0,1,0,angle])

def position(t, p0, p1, period):
    phase=2*math.pi*t/period
    # At t=0 start at endpoint p0, move smoothly to p1, then back.
    k=0.5*(1.0-math.cos(phase))
    x=p0[0]+(p1[0]-p0[0])*k
    y=p0[1]+(p1[1]-p0[1])*k
    dk=(math.pi/period)*math.sin(phase)
    vx=(p1[0]-p0[0])*dk
    vy=(p1[1]-p0[1])*dk
    return x,y,vx,vy

print('SCATTERED MOTION ACTIVE seed=%d: dog and human move diagonally' % SEED)
last_dog_angle=last_human_angle=0.0
n=0
while sim.step(timestep)!=-1:
    t=sim.getTime()
    dx,dy,dvx,dvy=position(t,DOG_START,DOG_END,DOG_PERIOD)
    hx,hy,hvx,hvy=position(t,HUMAN_START,HUMAN_END,HUMAN_PERIOD)
    dog_t.setSFVec3f([dx,dy,terrain_height(dx,dy)+0.01])
    human_t.setSFVec3f([hx,hy,terrain_height(hx,hy)+0.01])
    if math.hypot(dvx,dvy)>1e-5:
        last_dog_angle=math.atan2(dvy,dvx)
    if math.hypot(hvx,hvy)>1e-5:
        last_human_angle=math.atan2(hvy,hvx)
    dog_rot.setSFRotation([0,0,1,last_dog_angle])
    human_rot.setSFRotation([0,0,1,last_human_angle])
    gait_d=0.22*math.sin(2.7*t)
    for name,m in [('DOG_FRONT_LEFT_LEG',1),('DOG_FRONT_RIGHT_LEG',-1),
                   ('DOG_BACK_LEFT_LEG',-1),('DOG_BACK_RIGHT_LEG',1)]:
        swing_limb(name,m*gait_d)
    gait_h=0.32*math.sin(2.2*t)
    for name,m in [('HUMAN_LEFT_LEG',1),('HUMAN_RIGHT_LEG',-1),
                   ('HUMAN_LEFT_ARM',-1),('HUMAN_RIGHT_ARM',1)]:
        swing_limb(name,m*gait_h)
    n+=1
    if n % max(1,round(5000/timestep))==0:
        print('SCATTER seed=%d t=%.1f dog=(%.2f,%.2f) human=(%.2f,%.2f)' %
              (SEED,t,dx,dy,hx,hy))
