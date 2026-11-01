# Hand Rotation + Right-Hand Rules (duck_cv)

Webcam hand tracking (MediaPipe) drives a live Three.js viewer with a rigged hand
model. A trained pose classifier picks which physics rule to show; finger-shape
tracking moves everything in real time.

| State | Pose (right hand) | Viewer shows |
|---|---|---|
| 0 Idle | open palm / default | the plane and the hand only |
| 1 Fleming | thumb + index + middle out | right-hand **generator** rule: B, I, v arrows, predicted v × B, roll/pitch/yaw |
| 2 Wire | fist with the thumb out | right-hand **grip** rule: wire along the thumb, circular field B, `B = μ₀I / 2πr` |

Two layers, kept separate:
- **What to show:** `pose_classifier.py` (a trained model) + `StateLock` in `gesture_stabilizer.py`.
- **How it moves:** finger directions from the image shape + foreshortening (`rotate.py`), as before.

## Files
| File | What it is |
|---|---|
| `rotate.py` | Tracker + local server (http://localhost:8000). |
| `viewer.html` | 3D/2D viewer. Must sit next to `rotate.py`. |
| `collect_poses.py` | STEP 2: record labelled pose data -> `pose_data.csv`. |
| `train_classifier.py` | STEP 3: train/compare SVM, RF, MLP + rule baseline -> `pose_model.pkl` (pose data uses rotation-invariant shape features). |
| `pose_classifier.py` | STEP 4: load the model; `python pose_classifier.py` is a live test. |
| `gesture_stabilizer.py` | `StateLock`: hold / toggle trigger logic. |
| `test_state_lock.py` | Unit tests for `StateLock` (`python -m unittest test_state_lock`). |
| `simulate_trigger_modes.py` | Hold vs toggle on scripted, noisy classifier output. |
| `replay_recorded_takes.py` | Replays recorded takes (leave-one-take-out) to show where the classifier makes mistakes. |
| `requirements_rotate.txt` | Packages for this tool (Python 3.9-3.12). |
| `build_exe.bat` | Optional: builds a Windows `rotate.exe` with PyInstaller. |

## Train the pose classifier
```
pip install -r requirements_rotate.txt
python collect_poses.py          # p open_palm, f fleming, g wire_grip, x none; h = next variation; n = new round
python train_classifier.py --data pose_data.csv --model pose_model.pkl
python pose_classifier.py        # live check of the model
```
Collect at least 5 rounds (change distance 40-70 cm, position, lighting between
rounds, press `n`), with all four classes in every round. Most important
variations: Fleming while slowly rotating and thumb down; wire grip with every
thumb direction; `none` with a thumb-tucked fist, peace sign, L/gun, and moving
between poses. The split is grouped by round, so the accuracy reported is for a
new session.

## Run
```
python rotate.py
```
Browser opens at http://localhost:8000. Optional: put `hand.glb` (right-hand rig)
next to `rotate.py`, or drag a .glb onto the page. Without `pose_model.pkl` the
viewer stays in Idle; use the `0 / 1 / 2` keys to force a state.

## Controls (webcam window)
- `t`: trigger mode. **hold** (default): a state lasts while its pose is held and
  fades back to Idle ~0.5 s after release. **toggle**: a state stays until another
  pose is held; open palm returns to Idle.
- `c`: re-capture the zero reference (it is captured automatically on entering Fleming)
- `0` `1` `2`: force a state
- `d`: flip depth sign (default +1)
- `q`: quit

## Axes, state 1 (matches the linear-rail diagram)
| Finger | Axis | Color | Angle | Generator rule |
|---|---|---|---|---|
| Index | x (forward) | red | Roll | Field B |
| Middle | y (side) | green | Pitch | Current I |
| Thumb | z (up) | blue | Yaw | Motion v |

Rest pose (right hand): index at camera, thumb up, middle pointing left.
Physics check: predicted current = v x B (amber arrow).

## Wire, state 2
Thumb = current I along the wire (green); curled fingers = magnetic field B (red
rings). Seen from the tip of I, B circles anticlockwise. When I points straight
at you, the 2D view adds the textbook front view (⊙ toward you, ⊗ away).
