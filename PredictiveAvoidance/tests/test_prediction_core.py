import math
import os
import sys
import unittest
from pathlib import Path
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / 'controllers' / 'predictive_robot'
sys.path.insert(0, str(MODEL_DIR))
from neurofuzzy import NeuroFuzzyRisk
from prediction_core import TemporalRiskEstimator

class LearnedRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ai = NeuroFuzzyRisk(MODEL_DIR / 'risk_model.json')

    def test_near_is_riskier_than_far_at_zero_closing(self):
        self.assertGreater(self.ai.predict(.4,0), self.ai.predict(3,0))

    def test_closing_increases_risk_at_fixed_distance(self):
        self.assertGreater(self.ai.predict(2,1.4), self.ai.predict(2,0))

    def test_no_depth_is_not_a_model_detection(self):
        self.assertEqual(self.ai.predict(math.inf,1),0.0)

    def test_robot_ego_motion_static_box(self):
        est = TemporalRiskEstimator(self.ai, sample_period=.2)
        est.update(0,2.,0,0,0)
        obs=est.update(.5,1.5,.5,0,0)
        self.assertTrue(obs.rate_valid)
        self.assertAlmostEqual(obs.ego_forward_mps,1,places=4)
        self.assertAlmostEqual(obs.possible_obstacle_approach_mps,0,places=4)
        self.assertTrue(0<=obs.learned_risk<=1)

    def test_turn_invalidates_rate(self):
        est = TemporalRiskEstimator(self.ai, sample_period=.2)
        est.update(0,2.,0,0,0)
        obs=est.update(.5,1.8,.1,0,.3)
        self.assertFalse(obs.rate_valid)
        self.assertTrue(math.isinf(obs.ttc_s))

if __name__=='__main__':
    unittest.main()
