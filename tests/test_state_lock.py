"""
Unit tests for StateLock (app/state_lock.py): the hold and toggle trigger
modes that decide which viewer state (0 idle, 1 Fleming, 2 wire) is shown.

Run from the project folder: python -m unittest discover -s tests -v
"""

import unittest
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from state_lock import (  # noqa: E402
    ENTER_FRAMES,
    RELEASE_SEC,
    TOGGLE_FRAMES,
    StateLock,
)

DT = 1 / 30  # one frame at 30 fps

FLEMING = {"fleming": 0.9, "none": 0.1}
WIRE = {"wire_grip": 0.9, "none": 0.1}
PALM = {"open_palm": 0.9, "none": 0.1}
NONE = {"none": 0.9, "fleming": 0.05, "wire_grip": 0.05}
WEAK_FLEMING = {"fleming": 0.4, "none": 0.6}      # below ENTER, above STAY
MISREAD = {"fleming": 0.1, "none": 0.9}           # below STAY


class Clock:
    """Feeds frames into a lock at a fixed frame rate."""

    def __init__(self, lock):
        self.lock = lock
        self.t = 0.0

    def run(self, probs, frames, hidden=None):
        for _ in range(frames):
            self.lock.update(probs, self.t, hidden)
            self.t += DT
        return self.lock.state

    def run_seconds(self, probs, seconds, hidden=None):
        return self.run(probs, int(round(seconds / DT)), hidden)


class HoldModeTest(unittest.TestCase):
    def setUp(self):
        self.lock = StateLock("hold")
        self.clock = Clock(self.lock)

    def test_starts_idle(self):
        self.assertEqual(self.lock.state, 0)

    def test_enters_after_enter_frames_not_before(self):
        self.assertEqual(self.clock.run(FLEMING, ENTER_FRAMES - 1), 0)
        self.assertGreater(self.lock.progress, 0.8)
        self.assertEqual(self.lock.candidate, 1)
        self.assertEqual(self.clock.run(FLEMING, 1), 1)

    def test_brief_flash_does_not_enter(self):
        self.clock.run(FLEMING, ENTER_FRAMES // 2)
        self.assertEqual(self.clock.run(NONE, 30), 0)
        self.assertEqual(self.lock.changes, 0)

    def test_weak_confidence_cannot_enter_but_can_stay(self):
        self.assertEqual(self.clock.run(WEAK_FLEMING, 60), 0)
        self.clock.run(FLEMING, ENTER_FRAMES)
        self.assertEqual(self.clock.run(WEAK_FLEMING, 90), 1)

    def test_short_misread_is_forgiven(self):
        self.clock.run(FLEMING, ENTER_FRAMES)
        self.clock.run_seconds(MISREAD, RELEASE_SEC * 0.6)
        self.assertLess(self.lock.fade, 1.0)            # visuals start fading
        self.assertEqual(self.clock.run(FLEMING, 1), 1)
        self.assertEqual(self.lock.fade, 1.0)           # and come straight back

    def test_release_returns_to_idle_after_grace(self):
        self.clock.run(FLEMING, ENTER_FRAMES)
        self.assertEqual(self.clock.run_seconds(NONE, RELEASE_SEC - 2 * DT), 1)
        self.assertEqual(self.clock.run_seconds(NONE, 3 * DT), 0)

    def test_one_hidden_finger_keeps_fleming(self):
        self.clock.run(FLEMING, ENTER_FRAMES)
        self.assertEqual(self.clock.run_seconds(MISREAD, 2.0, hidden=[True, False, False]), 1)

    def test_two_hidden_fingers_is_a_release(self):
        # A fist hides index and middle: that is letting go, not rotating.
        self.clock.run(FLEMING, ENTER_FRAMES)
        self.assertEqual(self.clock.run_seconds(MISREAD, 1.0, hidden=[True, True, False]), 0)

    def test_hidden_finger_does_not_hold_wire(self):
        self.clock.run(WIRE, ENTER_FRAMES)
        self.assertEqual(self.clock.run_seconds(NONE, 1.0, hidden=[True, False, False]), 0)

    def test_fleming_to_wire_switches_directly(self):
        self.clock.run(FLEMING, ENTER_FRAMES)
        states = []
        for _ in range(ENTER_FRAMES):
            states.append(self.clock.run(WIRE, 1))
        self.assertEqual(states[-1], 2)
        self.assertNotIn(0, states)                     # never passes through idle

    def test_hand_lost_releases_after_grace(self):
        self.clock.run(FLEMING, ENTER_FRAMES)
        self.assertEqual(self.clock.run_seconds(None, RELEASE_SEC * 0.5), 1)
        self.assertEqual(self.clock.run_seconds(None, RELEASE_SEC), 0)

    def test_wire_stay_is_stricter_than_fleming(self):
        # Thumb-tucked fist: mostly none, partly reads as wire_grip.
        tucked = {"none": 0.65, "wire_grip": 0.35}   # below the wire STAY_CONF
        self.clock.run(WIRE, ENTER_FRAMES)
        self.assertEqual(self.clock.run_seconds(tucked, 1.0), 0)

    def test_open_palm_releases(self):
        self.clock.run(FLEMING, ENTER_FRAMES)
        self.assertEqual(self.clock.run_seconds(PALM, RELEASE_SEC + DT), 0)


class ToggleModeTest(unittest.TestCase):
    def setUp(self):
        self.lock = StateLock("toggle")
        self.clock = Clock(self.lock)

    def test_switches_after_toggle_frames_not_before(self):
        self.assertEqual(self.clock.run(FLEMING, TOGGLE_FRAMES - 1), 0)
        self.assertEqual(self.clock.run(FLEMING, 1), 1)

    def test_stays_after_release(self):
        self.clock.run(FLEMING, TOGGLE_FRAMES)
        self.assertEqual(self.clock.run_seconds(NONE, 5.0), 1)
        self.assertEqual(self.clock.run_seconds(None, 5.0), 1)

    def test_open_palm_returns_to_idle(self):
        self.clock.run(FLEMING, TOGGLE_FRAMES)
        self.assertEqual(self.clock.run(PALM, TOGGLE_FRAMES), 0)

    def test_switch_to_wire(self):
        self.clock.run(FLEMING, TOGGLE_FRAMES)
        self.assertEqual(self.clock.run(WIRE, TOGGLE_FRAMES), 2)

    def test_interrupted_streak_restarts(self):
        self.clock.run(FLEMING, TOGGLE_FRAMES - 2)
        self.clock.run(NONE, 1)
        self.assertEqual(self.clock.run(FLEMING, TOGGLE_FRAMES - 2), 0)


class ControlTest(unittest.TestCase):
    def test_toggle_mode_flips_and_keeps_state(self):
        lock = StateLock("hold")
        Clock(lock).run(FLEMING, ENTER_FRAMES)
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


if __name__ == "__main__":
    unittest.main()
