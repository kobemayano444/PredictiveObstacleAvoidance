"""Experimental sonar-based side threat estimator for Webots Pioneer 3-DX.

Angles and XY mounting points come from Pioneer3dx.proto (Webots R2025a):
so0/so1: robot left (+Y); so6/so7: robot right (-Y).

Estimates are world-frame *sonar contact-point* velocities, not verified
obstacle-center velocities. A single ray cannot identify a specific object.
No Webots API dependency: may be tested with ordinary Python.
"""
import math

# (robot X, robot Y, azimuth relative to robot +X, side)
# Sensor emit direction was checked against the axis-angle transformations
# in the official Pioneer3dx.proto.
SONAR_BEAMS = {
    0: (0.0610,  0.1402, math.radians(90), "LEFT"),
    1: (0.1103,  0.1223, math.radians(50), "LEFT"),
    6: (0.1103, -0.1201, math.radians(-50), "RIGHT"),
    7: (0.0610, -0.1381, math.radians(-90), "RIGHT"),
}


def sonar_contact_world(idx, distance, robot_x, robot_y, yaw):
    """Approximate point where a sonar ray meets a surface, world XY."""
    sx, sy, azimuth, _ = SONAR_BEAMS[idx]
    local_x = sx + distance * math.cos(azimuth)
    local_y = sy + distance * math.sin(azimuth)
    c, s = math.cos(yaw), math.sin(yaw)
    return (robot_x + c * local_x - s * local_y,
            robot_y + s * local_x + c * local_y)


class SideMotionTracker:
    """Maintain separately filtered sonar contact estimates on each side.

    Motion inferred from consecutive observations on the SAME ray. When the
    sensor switches rays, the velocity estimate is retained only briefly.
    World-coordinate differences compensate for the Pioneer's own translation
    and rotation, but moving contact points and missed echoes cause errors.
    """
    def __init__(self):
        self.tracks = {side: None for side in ("LEFT", "RIGHT")}

    def update(self, t, rx, ry, yaw, sonar_ranges,
               robot_vx, robot_vy, horizon=5.0):
        threats = []
        for side, ids in (("LEFT", (0, 1)), ("RIGHT", (6, 7))):
            valid = [(i, sonar_ranges.get(i, float("inf"))) for i in ids]
            valid = [(i, d) for i, d in valid
                     if math.isfinite(d) and 0.12 <= d < 3.5]
            if not valid:
                previous = self.tracks[side]
                if previous is not None and t - previous["time"] > 0.8:
                    self.tracks[side] = None
                continue

            # Prefer the same beam to reduce point-jump when both are visible.
            previous = self.tracks[side]
            if previous is not None:
                matches = [(i, d) for i, d in valid if i == previous["beam"]]
                beam, distance = (matches or valid)[0]
            else:
                beam, distance = min(valid, key=lambda p: p[1])
            px, py = sonar_contact_world(beam, distance, rx, ry, yaw)

            vx = vy = 0.0
            samples = 1
            if previous is not None and 0.12 <= t - previous["time"] <= 0.9:
                dt = t - previous["time"]
                samples = previous["samples"] + 1
                if beam == previous["beam"]:
                    inst_vx = (px - previous["x"]) / dt
                    inst_vy = (py - previous["y"]) / dt
                    # Sonar echo handovers can produce nonphysical speeds.
                    if math.hypot(inst_vx, inst_vy) < 2.0:
                        if previous["samples"] <= 1:
                            vx, vy = inst_vx, inst_vy
                        else:
                            vx = .55 * previous["vx"] + .45 * inst_vx
                            vy = .55 * previous["vy"] + .45 * inst_vy
                    else:
                        vx, vy = previous["vx"], previous["vy"]
                else:
                    vx, vy = previous["vx"], previous["vy"]

            self.tracks[side] = {
                "time": t, "beam": beam, "range": distance,
                "x": px, "y": py, "vx": vx, "vy": vy,
                "samples": samples
            }

            # Position relative to robot, expressed in its current XY frame.
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = px - rx, py - ry
            ahead = c * dx + s * dy
            lateral_left = -s * dx + c * dy
            relative_vx, relative_vy = vx - robot_vx, vy - robot_vy
            vr2 = relative_vx ** 2 + relative_vy ** 2
            tca = max(0.0, min(horizon,
                -(dx * relative_vx + dy * relative_vy) / vr2
            )) if vr2 > 0.02 and samples > 1 else float("inf")
            dca = math.hypot(dx + relative_vx * tca,
                             dy + relative_vy * tca) if math.isfinite(tca) else float("inf")

            # Inward velocity relative to the original robot-side direction.
            inward_speed = -math.copysign(1, lateral_left) * (
                -s * vx + c * vy
            ) if abs(lateral_left) > .05 else 0.0

            # Conservative side safety plus an estimated closest approach.
            # Do not 'predict' beyond sensor field of view or in a rear zone.
            in_zone = -0.25 <= ahead <= 2.8 and abs(lateral_left) <= 2.6
            predicted_collision = (
                in_zone and tca < 4.5 and dca < .85 and
                (abs(inward_speed) > .08 or distance < 1.5)
            )
            emerging_threat = (
                in_zone and 0.2 < ahead < 2.8 and distance < 2.35
                and inward_speed > .12 and samples > 1
            )
            close_threat = in_zone and distance < 1.15
            alert = predicted_collision or emerging_threat or close_threat
            threats.append({
                "side": side, "beam": beam, "distance": distance,
                "x": px, "y": py, "vx": vx, "vy": vy,
                "ahead": ahead, "lateral_left": lateral_left,
                "inward_mps": max(0.0, inward_speed),
                "tca_s": tca, "dca_m": dca,
                "alert": alert, "samples": samples,
            })
        return threats
