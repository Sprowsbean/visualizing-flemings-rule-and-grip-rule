"""
Unit tests for StateLock (app/state_lock.py): the belief filter that decides
which viewer state (0 idle, 1 Fleming, 2 wire) is shown, in hold and toggle mode.

Run from the project folder: python -m unittest discover -s tests -v
"""

import unittest
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from state_lock import (  # noqa: E402
    ENTER_BELIEF,
    FREEZE_BELOW,
    FREEZE_MAX_SEC,
    StateLock,
)

DT = 1 / 30  # one frame at 30 fps

FLEMING = {"fleming": 0.9, "none": 0.1}
WIRE = {"wire_grip": 0.9, "none": 0.1}
PALM = {"open_palm": 0.9, "none": 0.1}
NONE = {"none": 0.9, "fleming": 0.05, "wire_grip": 0.05}
WEAK_FLEMING = {"fleming": 0.4, "none": 0.6}      # too weak to enter, enough to stay
MISREAD = {"fleming": 0.1, "none": 0.9}           # the held pose read as something else
UNRELIABLE = FREEZE_BELOW - 0.1


class Clock:
    """Feeds frames into a lock at a fixed frame rate."""

    def __init__(self, lock):
        self.lock = lock
        self.t = 0.0

    def run(self, probs, frames, reliability=1.0):
        for _ in range(frames):
            self.lock.update(probs, self.t, reliability)
            self.t += DT
        return self.lock.state

    def run_seconds(self, probs, seconds, reliability=1.0):
        return self.run(probs, int(round(seconds / DT)), reliability)

    def frames_until(self, probs, state, limit=900, reliability=1.0):
        for i in range(limit):
            if self.run(probs, 1, reliability) == state:
                return i + 1
        return None


class HoldModeTest(unittest.TestCase):
    def setUp(self):
        self.lock = StateLock("hold")
        self.clock = Clock(self.lock)

    def test_starts_idle(self):
        self.assertEqual(self.lock.state, 0)
        self.assertAlmostEqual(float(self.lock.belief.sum()), 1.0)

    def test_confident_pose_enters_in_about_a_third_of_a_second(self):
        frames = self.clock.frames_until(FLEMING, 1)
        self.assertIsNotNone(frames)
        self.assertTrue(6 <= frames <= 12, frames)

    def test_progress_builds_before_entering(self):
        self.clock.run(FLEMING, 5)
        self.assertEqual(self.lock.state, 0)
        self.assertEqual(self.lock.candidate, 1)
        self.assertTrue(0.0 < self.lock.progress < 1.0)

    def test_brief_flash_does_not_enter(self):
        self.clock.run(FLEMING, 5)                       # ~0.17 s
        self.assertEqual(self.clock.run(NONE, 30), 0)
        self.assertEqual(self.lock.changes, 0)

    def test_weak_confidence_is_slow_to_enter_but_can_stay(self):
        self.assertEqual(self.clock.run(WEAK_FLEMING, 300), 0)      # 10 s: never enters
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run(WEAK_FLEMING, 300), 1)      # 10 s: stays

    def test_short_misread_is_forgiven(self):
        self.clock.run(FLEMING, 30)
        self.clock.run(MISREAD, 4)
        self.assertEqual(self.lock.fade, 1.0)            # a few bad frames: nothing shows yet
        self.clock.run(MISREAD, 5)
        self.assertEqual(self.lock.state, 1)
        self.assertLess(self.lock.fade, 1.0)             # longer: visuals start fading
        self.clock.run(FLEMING, 10)
        self.assertEqual(self.lock.state, 1)
        self.assertEqual(self.lock.fade, 1.0)            # and come back

    def test_release_returns_to_idle_within_about_half_a_second(self):
        self.clock.run(FLEMING, 30)
        frames = self.clock.frames_until(NONE, 0)
        self.assertTrue(6 <= frames <= 18, frames)

    def test_fleming_to_wire_switches_directly(self):
        self.clock.run(FLEMING, 30)
        states = [self.clock.run(WIRE, 1) for _ in range(20)]
        self.assertEqual(states[-1], 2)
        self.assertNotIn(0, states)                      # never passes through idle

    def test_hand_lost_releases(self):
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run(None, 4), 1)     # a dropped frame or two is nothing
        self.assertEqual(self.clock.run_seconds(None, 1.0), 0)

    def test_tucked_fist_releases_the_wire(self):
        tucked = {"none": 0.65, "wire_grip": 0.35}       # near-miss: partly reads as wire_grip
        self.clock.run(WIRE, 30)
        self.assertEqual(self.clock.run_seconds(tucked, 1.5), 0)

    def test_open_palm_releases_fast(self):
        self.clock.run(FLEMING, 30)
        self.assertLessEqual(self.clock.frames_until(PALM, 0), 8)


class ReliabilityTest(unittest.TestCase):
    """Unreliable frames (occlusion, palm edge-on, hand mid-move) are not evidence."""

    def setUp(self):
        self.lock = StateLock("hold")
        self.clock = Clock(self.lock)

    def test_occluded_misread_does_not_drop_the_state(self):
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run_seconds(MISREAD, FREEZE_MAX_SEC - 0.2, UNRELIABLE), 1)
        self.assertTrue(self.lock.frozen)
        self.assertEqual(self.lock.fade, 1.0)

    def test_same_misread_on_reliable_frames_does_drop_it(self):
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run_seconds(MISREAD, FREEZE_MAX_SEC - 0.2, 1.0), 0)

    def test_freeze_is_not_forever(self):
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run_seconds(MISREAD, FREEZE_MAX_SEC + 3.0, UNRELIABLE), 0)

    def test_unreliable_frames_cannot_start_a_state_quickly(self):
        self.assertEqual(self.clock.run_seconds(FLEMING, FREEZE_MAX_SEC - 0.2, UNRELIABLE), 0)

    def test_state_recovers_when_reliability_returns(self):
        self.clock.run(FLEMING, 30)
        self.clock.run_seconds(MISREAD, 1.0, UNRELIABLE)
        self.assertEqual(self.clock.run(FLEMING, 30, 1.0), 1)
        self.assertFalse(self.lock.frozen)

    def test_medium_reliability_slows_the_release(self):
        self.clock.run(FLEMING, 30)
        full = Clock(StateLock("hold"))
        full.run(FLEMING, 30)
        self.assertGreater(self.clock.frames_until(MISREAD, 0, reliability=0.5),
                           full.frames_until(MISREAD, 0, reliability=1.0))


class ToggleModeTest(unittest.TestCase):
    def setUp(self):
        self.lock = StateLock("toggle")
        self.clock = Clock(self.lock)

    def test_enters_on_a_confident_pose(self):
        frames = self.clock.frames_until(FLEMING, 1)
        self.assertTrue(6 <= frames <= 12, frames)

    def test_stays_after_release(self):
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run_seconds(NONE, 5.0), 1)
        self.assertEqual(self.clock.run_seconds(None, 5.0), 1)
        self.assertEqual(self.lock.fade, 1.0)

    def test_open_palm_returns_to_idle(self):
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run(PALM, 30), 0)

    def test_switch_to_wire(self):
        self.clock.run(FLEMING, 30)
        self.assertEqual(self.clock.run(WIRE, 30), 2)

    def test_brief_flash_does_not_switch(self):
        self.clock.run(FLEMING, 30)
        self.clock.run(WIRE, 4)
        self.assertEqual(self.clock.run(NONE, 30), 1)


class ControlTest(unittest.TestCase):
    def test_toggle_mode_flips_and_keeps_state(self):
        lock = StateLock("hold")
        Clock(lock).run(FLEMING, 30)
        self.assertEqual(lock.toggle_mode(), "toggle")
        self.assertEqual(lock.state, 1)
        self.assertEqual(lock.toggle_mode(), "hold")

    def test_force_and_change_counter(self):
        lock = StateLock("hold")
        lock.force(2)
        lock.force(2)
        lock.force(0)
        self.assertEqual(lock.state, 0)
        self.assertEqual(lock.changes, 2)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            StateLock("sticky")

    def test_slow_frame_rate_keeps_similar_timing(self):
        # Half the frame rate: each frame counts for two, so wall-clock time is close.
        lock = StateLock("hold")
        t, frames = 0.0, 0
        while lock.state != 1 and frames < 100:
            lock.update(FLEMING, t)
            t += 2 * DT
            frames += 1
        self.assertTrue(3 <= frames <= 7, frames)

    def test_belief_threshold_is_what_enters(self):
        lock = StateLock("hold")
        clock = Clock(lock)
        clock.frames_until(FLEMING, 1)
        self.assertEqual(lock.state, 1)
        self.assertGreaterEqual(ENTER_BELIEF, 0.5)


if __name__ == "__main__":
    unittest.main()
