# Pose thresholds: how a frame becomes Open palm, Fleming, Wire grip or None

There is no single threshold per feature. The MLP classifier weighs all 19 shape
features together, using weights it learned in training, and outputs four
probabilities. On top of that, the app applies hand-set thresholds at two points:
the **entry gate** (on the 19 features) and the **state lock** (on the probabilities).

```
19 shape features -> MLP -> 4 probabilities -> entry gate -> state lock -> state shown
                          (no thresholds)     (features)     (probabilities)
```

## 1. The classifier: no thresholds

For each frame the MLP gives `open_palm`, `fleming`, `wire_grip` and `none`
probabilities that add up to 1. A curl of 0.9 does not mean "curled" on its own;
it depends on the other 18 numbers too.

## 2. Entry gate: the only hand-set thresholds on the 19 features

Code: `pose_entry_gates`, `apply_entry_gate` in `app/hand_tracking.py`.

These apply only when a pose wants to **start**. The pose already being shown is
never gated, so it is not dropped when a finger looks short for a moment.

| Pose | May start only if | Median in our data |
|---|---|---|
| **Fleming** | index curl **> 1.0** (straight) | 1.33 |
| | middle curl **> 0.7** | 1.11 |
| | ring curl **< 1.15** (bent) | 0.72 |
| | thumb out **> 0.6** | 1.38 |
| **Wire grip** | index curl **< 1.05** (bent) | 0.76 |
| | middle curl **< 1.0** (bent) | 0.70 |
| | thumb out **> 0.7** | 1.24 |
| **Open palm** | no gate | |
| **None** | no gate | |

- **Curl** = d(fingertip, wrist) / d(finger's middle joint, wrist): above 1 is
  straight, below 1 is curled.
- **Thumb out** = d(thumb tip, centre of the four knuckles) / palm span.

If a frame fails its gate, that pose's probability is moved to `none`.

How often frames of each recorded class pass each gate (all 10,109 samples):

| Recorded as | Pass the Fleming gate | Pass the wire gate |
|---|---|---|
| fleming | **85.4%** | 3.2% |
| wire_grip | 5.7% | **78.8%** |
| none | 20.1% | 1.5% |
| open_palm | 0.0% | 0.0% |

The gates are deliberately loose. They block the obvious look-alikes, such as a
tucked thumb (the `none` median thumb-out is 0.58) or a peace sign with a
straight ring finger, while letting most real poses through. The state lock only
needs a run of agreeing frames to start, so a few blocked frames do not matter.
On 167 recorded takes the gate cut false starts from 26 to 14.

## 3. State lock: thresholds on the probabilities

Code: `StateLock` in `app/state_lock.py`.

| Threshold | Value | Meaning |
|---|---|---|
| `ENTER_CONF` | 0.5 | a pose you are not in counts as evidence only if its probability is at least 0.5 |
| `STAY_CONF` | 0.3 Fleming, 0.4 wire | while held, the pose stays as long as its probability is at least this and no rival pose is above 0.5 |
| `ENTER_BELIEF` | 0.8 | the running belief must reach 80% to switch the state on (about 0.3 s) |
| `LEAVE_BELIEF` | 0.35 | the state turns off when the belief falls to 35% (about 0.2 s after release) |
| `FREEZE_BELOW` | 0.35 trust | a frame with a trust score below this does not count at all, for up to 2 s |

## Open palm and None

They have no thresholds of their own.

- **Hold mode** (default): both `open_palm` and `none` count as evidence for Idle.
- **Toggle mode** (key `t`): only `open_palm` asks for Idle; `none` never ends a state.

## Not used live

`PoseClassifier.predict` in `app/pose_classifier.py` has
`CONFIDENCE_THRESHOLD = 0.6`, but the live app does not call it. `app/rotate.py`
uses `probabilities()` and passes all four numbers to the entry gate and the
state lock.
