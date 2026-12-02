"""Online temporal front-depth estimator used by trained neuro-fuzzy model.

No look-ahead ground truth or Supervisor coordinates are read during inference.
The model sees only robot sensor data. Depth min in an ROI does NOT identify
an obstacle over time; changes in surfaces or rotation may invalidate velocity.
"""
import math
from dataclasses import dataclass


@dataclass
class RiskObservation:
    front_m: float
    closing_mps: float
    ego_forward_mps: float
    possible_obstacle_approach_mps: float
    ttc_s: float
    learned_risk: float
    rate_valid: bool


class TemporalRiskEstimator:
    def __init__(self, risk_model, sample_period=0.25):
        self.risk_model = risk_model
        self.sample_period = sample_period
        self.last = None
        self.closing_mps = 0.0
        self.ego_mps = 0.0
        self.possible_motion_mps = 0.0
        self.rate_valid = False

    def update(self, t, distance, x, y, yaw):
        valid_depth = math.isfinite(distance) and distance > 0
        if self.last is None:
            self.last = (t, distance, x, y, yaw)
        else:
            t0, d0, x0, y0, h0 = self.last
            dt = t-t0
            if dt >= self.sample_period:
                self.last = (t, distance, x, y, yaw)
                dh = math.atan2(math.sin(yaw-h0), math.cos(yaw-h0))
                valid_pair = valid_depth and math.isfinite(d0) and d0 > 0
                jump = abs(distance-d0) if valid_pair else math.inf
                if valid_pair and abs(dh)<0.09 and jump<0.75:
                    raw_closing = (d0-distance)/dt
                    self.closing_mps = (0.5*self.closing_mps+0.5*raw_closing
                                        if self.rate_valid else raw_closing)
                    self.ego_mps = ((x-x0)*math.cos(h0)+(y-y0)*math.sin(h0))/dt
                    # Diagnostic only; not a reliable estimate of object velocity.
                    self.possible_motion_mps = self.closing_mps-self.ego_mps
                    self.rate_valid = True
                else:
                    self.closing_mps = 0.0
                    self.ego_mps = 0.0
                    self.possible_motion_mps = 0.0
                    self.rate_valid = False
        ttc = (distance/self.closing_mps
               if valid_depth and self.rate_valid and self.closing_mps>0.12
               else math.inf)
        learned_risk = self.risk_model.predict(
            distance, self.closing_mps if self.rate_valid else 0.0
        )
        return RiskObservation(
            distance,self.closing_mps,self.ego_mps,self.possible_motion_mps,
            ttc,learned_risk,self.rate_valid
        )
