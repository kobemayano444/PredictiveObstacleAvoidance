"""Offline geometry/logic checks (not a Webots collision test)."""
import math
import unittest
from side_motion import SideMotionTracker, sonar_contact_world

class SideMotionTests(unittest.TestCase):
    def test_pioneer_left_and_right_sensors(self):
        lx, ly = sonar_contact_world(0, 1.0, 0, 0, 0)
        rx, ry = sonar_contact_world(7, 1.0, 0, 0, 0)
        self.assertGreater(ly, 0.9)
        self.assertLess(ry, -0.9)
        self.assertAlmostEqual(lx, rx, places=4)

    def test_pose_rotation(self):
        x, y = sonar_contact_world(0, 1.0, 0, 0, math.pi/2)
        self.assertLess(x, -0.9)
        self.assertAlmostEqual(y, 0.061, places=3)

    def test_right_obstacle_approaching(self):
        t = SideMotionTracker()
        t.update(0.0, 0.0, 0.0, 0.0, {6:2.1}, 0.0, 0.0)
        result = t.update(0.3, 0.05, 0.0, 0.0, {6:1.85}, 0.16, 0.0)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['side'], 'RIGHT')
        self.assertGreater(result[0]['inward_mps'], 0.25)
        self.assertTrue(result[0]['alert'])

    def test_static_distant_side_target_no_threat(self):
        t = SideMotionTracker()
        t.update(0, 0, 0, 0, {7:2.9}, 0, 0)
        result = t.update(0.3, 0, 0, 0, {7:2.9}, 0, 0)
        self.assertFalse(result[0]['alert'])

    def test_close_proximity_fallback(self):
        t = SideMotionTracker()
        result = t.update(0, 0, 0, 0, {1:0.9}, 0, 0)
        self.assertEqual(result[0]['side'], 'LEFT')
        self.assertTrue(result[0]['alert'])

if __name__ == '__main__':
    unittest.main()
