
from controller import Supervisor
import math

# The simulation supervisor
supervisor = Supervisor()
timestep = int(supervisor.getBasicTimeStep())

# Find our moving obstacle
box = supervisor.getFromDef("MOVING_BOX")

if box is None:
    raise RuntimeError(
        "MOVING_BOX not found in the Scene Tree"
    )

# Access the obstacle's position
position = box.getField("translation")
initial_position = position.getSFVec3f()

# Experimental movement parameters
AMPLITUDE = 1.5   # meters
PERIOD = 8.0      # seconds per cycle

print("MOVING OBSTACLE CONTROLLER ACTIVE")

while supervisor.step(timestep) != -1:

    time = supervisor.getTime()

    # Smooth movement from side to side
    displacement = AMPLITUDE * math.sin(
        2 * math.pi * time / PERIOD
    )

    new_position = [
        initial_position[0] + displacement,
        initial_position[1],
        initial_position[2]
    ]

    position.setSFVec3f(new_position)
