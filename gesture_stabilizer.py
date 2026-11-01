"""
Frame-stability filter for gesture predictions.

The classifier runs per frame and is happy to change its mind mid-transition
-- as a hand moves from gun_pose into thumb_down it passes through poses that
look briefly like something else. Acting on every frame means flicker: spurious
fires, catch mode blinking on and off.

This holds the last N predictions and only promotes a label to "stable" once
all N agree. Anything less and the previous stable label is held, so the game
sees a calm, deliberate signal.

This is a DIFFERENT job from the rising-edge debounce in main.py: stability
decides *what* gesture is being held, the edge detector decides *when* a held
gesture counts as a new command.
"""

from collections import deque

STABILITY_FRAMES = 3


class GestureStabilizer:
    """Promotes a label to stable only after N consecutive identical reads."""

    def __init__(self, frames: int = STABILITY_FRAMES):
        if frames < 1:
            raise ValueError("frames must be at least 1")
        self._frames = frames
        self._recent = deque(maxlen=frames)
        self._stable_label = None

    def update(self, label):
        """
        Feed one frame's raw prediction (a label string, or None when no
        hand was detected / the reading was rejected) and get back the
        current stable label.
        """
        self._recent.append(label)

        if len(self._recent) == self._frames and len(set(self._recent)) == 1:
            self._stable_label = self._recent[0]

        return self._stable_label

    @property
    def stable_label(self):
        return self._stable_label

    def reset(self) -> None:
        """
        Drop all history. Called when the hand leaves the frame, so the
        gesture held before it disappeared can't combine with frames after
        it reappears to form a false "stable" run.
        """
        self._recent.clear()
        self._stable_label = None


# ---------------------------------------------------------------------------
# StateLock: which viewer state (0 idle, 1 Fleming, 2 wire) the hand is in.
# ---------------------------------------------------------------------------
#
# The pose classifier picks WHAT to show; the finger-shape tracking in rotate.py
# still drives HOW it moves. This class sits between the two and decides when a
# per-frame classifier opinion is strong and steady enough to change the state.
#
# Two trigger modes, switchable live so they can be compared in one session:
#
#   "hold"    States 1 and 2 are active only while their pose is held; state 0
#             is the default. Entering is strict (high confidence, several
#             frames); staying is lenient (low confidence is enough), and a
#             release only lands after RELEASE_SEC of not matching. That
#             asymmetry is what stops a misread at an awkward angle from
#             dropping the user back to idle mid-rotation.
#
#   "toggle"  A state stays until a DIFFERENT state's pose is confidently held
#             for TOGGLE_FRAMES. none / low confidence / no hand never change
#             it; open palm is how you get back to 0.

LABEL_STATE = {"open_palm": 0, "fleming": 1, "wire_grip": 2}
STATE_LABEL = {state: label for label, state in LABEL_STATE.items()}
STATE_NAMES = {0: "Idle", 1: "Fleming", 2: "Wire"}
TRIGGER_MODES = ("hold", "toggle")

ENTER_CONF = 0.6     # confidence needed to START a state (both modes); was 0.7, felt too strict
ENTER_FRAMES = 10    # hold: frames at ENTER_CONF to enter (~0.33 s at 30 fps)
TOGGLE_FRAMES = 20   # toggle: frames at ENTER_CONF to switch (~0.67 s)
# hold: confidence that is still enough to STAY in a state. Per state:
#   Fleming is lenient -- rotating it turns fingers edge-on or behind the hand
#   and the classifier misreads exactly the frames the user is exploring.
#   Wire is strict -- the grip is a compact fist that does not occlude itself,
#   and its nearest miss (thumb tucked) partly reads as wire_grip, so a lenient
#   bar would keep the wire on screen after the thumb went away.
STAY_CONF = {1: 0.3, 2: 0.4}   # wire was 0.5; lowered with ENTER_CONF
RELEASE_SEC = 0.5    # hold: how long a state survives not matching (grace window)


class StateLock:
    """
    Feed one frame at a time with update(probs, now, hidden) and read .state.

    probs   {label: probability} from the pose classifier, or None when no hand
            is detected. Missing labels count as 0.
    now     time in seconds (time.perf_counter() live, synthetic in tests).
    hidden  per-finger hidden flags [index, middle, thumb] from the tracker.

    Attributes after update():
      state      0 / 1 / 2
      candidate  state currently building toward a switch, or None
      progress   0..1, how far that switch has built
      fade       0..1, visual strength of the current state: 1 while matching,
                 falling to 0 across the hold-mode grace window
      changes    number of state changes so far (for comparing modes)
    """

    def __init__(self, mode: str = "hold"):
        self.set_mode(mode)
        self.state = 0
        self.changes = 0
        self._reset_tracking()

    def _reset_tracking(self) -> None:
        self._streak = {0: 0, 1: 0, 2: 0}
        self._miss_since = None
        self.candidate = None
        self.progress = 0.0
        self.fade = 1.0

    def set_mode(self, mode: str) -> None:
        if mode not in TRIGGER_MODES:
            raise ValueError(f"mode must be one of {TRIGGER_MODES}")
        self.mode = mode
        if hasattr(self, "_streak"):
            self._reset_tracking()

    def toggle_mode(self) -> str:
        self.set_mode("toggle" if self.mode == "hold" else "hold")
        return self.mode

    def force(self, state: int) -> None:
        """Debug keys 0/1/2: jump straight to a state."""
        self._switch(state)

    def _switch(self, state: int) -> None:
        if state != self.state:
            self.state = state
            self.changes += 1
        self._reset_tracking()

    def _build(self, targets, probs, needed: int) -> bool:
        """Count consecutive confident frames for each target state; switch when one is due."""
        best = None
        for s in targets:
            if probs.get(STATE_LABEL[s], 0.0) >= ENTER_CONF:
                self._streak[s] += 1
            else:
                self._streak[s] = 0
            if best is None or self._streak[s] > self._streak[best]:
                best = s
        for s in self._streak:
            if s not in targets:
                self._streak[s] = 0
        if best is not None and self._streak[best] > 0:
            self.candidate = best
            self.progress = min(self._streak[best] / needed, 1.0)
            if self._streak[best] >= needed:
                self._switch(best)
                return True
        else:
            self.candidate = None
            self.progress = 0.0
        return False

    def update(self, probs, now: float, hidden=None) -> int:
        if self.mode == "toggle":
            self._update_toggle(probs)
        else:
            self._update_hold(probs, now, hidden)
        return self.state

    def _update_toggle(self, probs) -> None:
        self.fade = 1.0
        if probs is None:
            self._streak = {0: 0, 1: 0, 2: 0}
            self.candidate, self.progress = None, 0.0
            return
        others = [s for s in (0, 1, 2) if s != self.state]
        self._build(others, probs, TOGGLE_FRAMES)

    def _matching(self, probs, hidden) -> bool:
        """Hold mode: is the current state's pose still (roughly) there?"""
        if probs is None:
            return False
        own = STATE_LABEL[self.state]
        if any(p >= ENTER_CONF for label, p in probs.items()
               if label != own and label in LABEL_STATE):
            return False                      # another state is clearly showing
        if probs.get(own, 0.0) >= STAY_CONF[self.state]:
            return True
        # Rotating the Fleming pose hides ONE finger behind the hand at some
        # angles and the classifier misreads it. A fist hides two or more, and
        # that is a release, so only a single hidden finger is forgiven.
        return self.state == 1 and hidden is not None and sum(map(bool, hidden)) == 1

    def _update_hold(self, probs, now: float, hidden) -> None:
        if self.state == 0:
            self.fade = 1.0
            if probs is None:
                self._streak = {0: 0, 1: 0, 2: 0}
                self.candidate, self.progress = None, 0.0
            else:
                self._build((1, 2), probs, ENTER_FRAMES)
            return

        # In state 1 or 2: the other active state can take over directly.
        other = 2 if self.state == 1 else 1
        if probs is not None and self._build((other,), probs, ENTER_FRAMES):
            return

        if self._matching(probs, hidden):
            self._miss_since = None
            self.fade = 1.0
            return

        if self._miss_since is None:
            self._miss_since = now
        elapsed = now - self._miss_since
        if elapsed >= RELEASE_SEC - 1e-6:   # tolerance: summed frame times drift below exact
            self._switch(0)
        else:
            self.fade = 1.0 - elapsed / RELEASE_SEC
