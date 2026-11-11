"""
StateLock: which viewer state (0 Idle, 1 Fleming, 2 Wire) the hand is in.

The pose classifier picks WHAT to show; the finger-shape tracking in rotate.py
still drives HOW it moves. StateLock sits between the two and decides when the
per-frame classifier output is strong, steady and trustworthy enough to change
the state.

How it decides: a sticky belief filter (an HMM forward filter over the three
states). Every frame:

    belief = normalise( (T @ belief) * likelihood ** (EVIDENCE_WEIGHT * reliability) )

  T            sticky transitions: a state keeps (1 - LEAK) of its belief. This
               is the regulariser -- one frame cannot move the state.
  likelihood   how well the classifier's probabilities fit each state.
  reliability  0..1 from hand_tracking.frame_reliability(). An unreliable frame
               (occluded finger, palm edge-on, hand mid-move) weighs little, and
               below FREEZE_BELOW it is not evidence at all: the state freezes
               rather than changing on landmarks MediaPipe had to invent.

Entering is strict, staying is lenient: a state starts at ENTER_BELIEF but is
only left once its belief falls to LEAVE_BELIEF, and while the held pose still
reads at STAY_CONF the frame is not evidence for leaving at all.

Two trigger modes, switchable live:
  "hold"    States 1 and 2 last while their pose is held; idle is the default.
            `none` frames and a lost hand pull back toward idle (~0.5 s).
  "toggle"  A state stays until a DIFFERENT pose is shown. `none` and a lost
            hand never change it; open palm is how you get back to idle.
"""

import numpy as np

LABEL_STATE = {"open_palm": 0, "fleming": 1, "wire_grip": 2}
STATE_LABEL = {state: label for label, state in LABEL_STATE.items()}
STATE_NAMES = {0: "Idle", 1: "Fleming", 2: "Wire"}
TRIGGER_MODES = ("hold", "toggle")

FRAME_SEC = 1 / 30       # the filter is tuned per frame at 30 fps; other rates are rescaled
LEAK = 0.01              # belief a state passes to each other state per frame (stickiness)
EVIDENCE_WEIGHT = 0.3    # exponent on the likelihood: how fast confident frames move the belief
ENTER_BELIEF = 0.8       # belief needed to START an active state
LEAVE_BELIEF = 0.35      # belief at which the current state is given up (hysteresis with the above)
ENTER_CONF = 0.5         # a pose we are NOT in counts only from this probability up
# Probability of the held pose that still counts as "still there". Fleming is
# lenient (rotating it turns fingers edge-on); wire is stricter (its nearest
# miss, the tucked fist, partly reads as wire_grip).
STAY_CONF = {1: 0.3, 2: 0.4}
# How much of a `none` reading still fits the pose we are in (hold mode), below
# STAY_CONF. Sets the release time: ~0.5 s of clear `none` at these values.
NONE_FITS = {1: 0.22, 2: 0.12}
FREEZE_BELOW = 0.35      # reliability under this = no evidence at all (the state freezes)
FREEZE_MAX_SEC = 2.0     # ... for at most this long; then frames count again at FREEZE_BELOW
FLOOR = 0.1              # least any state can fit a frame: caps one frame's pull at 10:1, so even a
                         # 100%-sure classifier needs ~8 frames to start a state, never 2 or 3


class StateLock:
    """
    Feed one frame at a time with update(probs, now, reliability) and read .state.

    probs        {label: probability} from the pose classifier, or None when no
                 hand is detected. Missing labels count as 0.
    now          time in seconds (time.perf_counter() live, synthetic in tests).
    reliability  0..1, how far this frame's landmarks can be trusted.

    Attributes after update():
      state      0 / 1 / 2
      belief     [idle, fleming, wire] probabilities, summing to 1
      candidate  the other state the belief is building toward, or None
      progress   0..1, how far that switch has built
      fade       0..1, visual strength of the current state (1 while it holds,
                 falling as its belief drops toward LEAVE_BELIEF)
      frozen     True while low reliability is holding the state still
      changes    number of state changes so far (for comparing modes)
    """

    def __init__(self, mode: str = "hold"):
        self.state = 0
        self.changes = 0
        self.set_mode(mode)

    def _reset_tracking(self) -> None:
        self.belief = np.full(3, LEAK)
        self.belief[self.state] = 1.0 - 2 * LEAK
        self._last_time = None
        self._frozen_since = None
        self.frozen = False
        self.candidate = None
        self.progress = 0.0
        self.fade = 1.0

    def set_mode(self, mode: str) -> None:
        if mode not in TRIGGER_MODES:
            raise ValueError(f"mode must be one of {TRIGGER_MODES}")
        self.mode = mode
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

    def _likelihood(self, probs):
        """How well this frame's classifier output fits each state, or None for 'says nothing'."""
        cur, hold = self.state, self.mode == "hold"
        if probs is None:                      # no hand in view
            if not hold or cur == 0:
                return None
            like = np.full(3, FLOOR)
            like[0] = 1.0
            like[cur] = NONE_FITS[cur]         # a vanished hand reads like a clear `none`
            return like

        none = probs.get("none", 0.0)
        like = np.zeros(3)
        spill = 0.0                            # weak readings of poses we are not in: treated as none
        for s in (1, 2):
            p = probs.get(STATE_LABEL[s], 0.0)
            if s == cur:
                like[s] = p
            elif p >= ENTER_CONF:
                like[s] = p
            else:
                spill += p
        palm = probs.get("open_palm", 0.0)
        if hold or cur == 0:
            like[0] = palm + none + spill      # anything that is not a pose is idle
        else:
            like[0] = palm                     # toggle: only an open palm asks for idle

        if cur != 0:
            own = like[cur]
            other = 2 if cur == 1 else 1
            if not hold:
                like[cur] = own + none + spill             # toggle: `none` never argues for leaving
            elif own >= STAY_CONF[cur] and like[other] == 0.0:
                like[cur] = max(own + none + spill, like[0])   # pose still there: no evidence to leave
            else:
                like[cur] = own + NONE_FITS[cur] * (none + spill)
        return np.maximum(like, FLOOR)

    def update(self, probs, now: float, reliability: float = 1.0) -> int:
        steps = 1.0
        if self._last_time is not None:
            steps = float(np.clip((now - self._last_time) / FRAME_SEC, 0.25, 4.0))
        self._last_time = now

        like = self._likelihood(probs)

        # Low reliability: this frame is not evidence. Freeze, but not forever.
        weight = float(np.clip(reliability, 0.0, 1.0))
        self.frozen = False
        if like is not None and probs is not None and weight < FREEZE_BELOW:
            if self._frozen_since is None:
                self._frozen_since = now
            if now - self._frozen_since < FREEZE_MAX_SEC:
                self.frozen = True
                like = None
            else:
                weight = FREEZE_BELOW
        else:
            self._frozen_since = None

        if like is not None:
            leak = 1.0 - (1.0 - LEAK) ** steps
            prior = self.belief * (1.0 - 3 * leak) + leak * self.belief.sum()
            post = prior * like ** (EVIDENCE_WEIGHT * weight * steps)
            self.belief = post / post.sum()

        self._decide()
        return self.state

    def _decide(self) -> None:
        b, cur = self.belief, self.state
        best = int(np.argmax(b))
        if best != cur:
            if best != 0 and b[best] >= ENTER_BELIEF:
                self._switch(best)             # an active pose is clearly showing
                return
            if best == 0 and b[cur] <= LEAVE_BELIEF:
                self._switch(0)                # the held pose is gone
                return

        others = [s for s in (0, 1, 2) if s != cur]
        lead = max(others, key=lambda s: b[s])
        if lead != 0 and b[lead] > 2 * LEAK:
            self.candidate, self.progress = lead, float(min(b[lead] / ENTER_BELIEF, 1.0))
        elif lead == 0 and cur != 0 and b[cur] < ENTER_BELIEF and self.mode == "toggle":
            self.candidate = 0
            self.progress = float(np.clip((ENTER_BELIEF - b[cur]) / (ENTER_BELIEF - LEAVE_BELIEF), 0.0, 1.0))
        else:
            self.candidate, self.progress = None, 0.0

        if cur == 0 or self.mode == "toggle":
            self.fade = 1.0
        else:
            self.fade = float(np.clip((b[cur] - LEAVE_BELIEF) / (ENTER_BELIEF - LEAVE_BELIEF), 0.0, 1.0))
