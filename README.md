# Visualizing Fleming's Rule and the Grip Rule

Webcam hand tracking (MediaPipe) drives a live Three.js viewer with a rigged hand
model. A trained pose classifier picks which physics rule to show; finger-shape
tracking moves everything in real time.

| State | Pose (right hand) | Viewer shows |
|---|---|---|
| 0 Idle | open palm / default | the plane and the hand only |
| 1 Fleming | thumb + index + middle out | right-hand **generator** rule: B, I, v arrows, predicted v × B, roll/pitch/yaw |
| 2 Wire | fist with the thumb out | right-hand **grip** rule: wire along the thumb, circular field B, `B = μ₀I / 2πr` |

Two layers, kept separate:
- **What to show:** `app/pose_classifier.py` (a trained model) + `StateLock` in `app/state_lock.py`.
- **How it moves:** finger directions from the image shape + foreshortening (`app/rotate.py`).

## Project layout

```
app/          🚀 DEPLOY: everything the live demo needs, and nothing else
  rotate.py          entry point: tracker + local server (http://localhost:8000)
  viewer.html        3D / 2D viewer
  pose_classifier.py loads models/pose_model.pkl and classifies the hand pose
  state_lock.py      hold / toggle trigger logic (which state is shown)
  hand_tracking.py   landmark + shape features (also used by training/)
  models/            pose_model.pkl (trained classifier)
  assets/            hand.glb (rigged right-hand model)
training/     🧪 BUILD THE MODEL
  collect_poses.py   record labelled pose data
  train_classifier.py train + compare models, save app/models/pose_model.pkl
  data/              pose_data.csv (the dataset behind the committed model)
tools/        🧪 TEST / ANALYSIS ONLY (never needed to run the app)
  replay_recorded_takes.py  where the classifier makes mistakes (leave-one-take-out)
  simulate_trigger_modes.py hold vs toggle on scripted, noisy classifier output
  make_pose_templates.py    finger templates for the 3D hand (rerun after collecting data)
tests/        🧪 unit tests (StateLock)
docs/         WORKFLOW.md: full collect -> train -> test -> run guide
```

Run everything from the project folder. Scripts find their files relative to
their own location, so the working directory does not matter.

## Run the app (deploy)
Needs Python 3.9-3.12 and a webcam. First time, on Windows:
```
git clone https://github.com/Sprowsbean/visualizing-flemings-rule-and-grip-rule.git
cd visualizing-flemings-rule-and-grip-rule
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app/rotate.py
```
(macOS / Linux: `source venv/bin/activate` instead of `venv\Scripts\activate`.)

After that, only the last command: `python app/rotate.py`. It opens the viewer
in your browser at http://localhost:8000: the camera view (with the tracker's
HUD) sits in a panel on the left and the 3D scene beside it, so everything is on
one page. Drag the panel's edge to resize it, or hide it with the **Camera**
button. To quit, click **Quit tracker** twice in the panel, or press Ctrl+C in
the terminal. Add `--window` to also open the separate OpenCV camera window.
Without `app/models/pose_model.pkl` the viewer stays in Idle; use **Force 0 / 1 / 2**
to force a state. You can also drag another .glb hand model onto the page.

Standalone Windows build: `build_exe.bat` -> `dist\rotate.exe` (bundles `app/` only).

## Train the pose classifier
```
python training/collect_poses.py     # p open_palm, f fleming, g wire_grip, x none; h = next variation; n = new round
python training/train_classifier.py  # -> app/models/pose_model.pkl, reports in training/reports/
python tools/make_pose_templates.py  # -> finger templates for the 3D hand in app/viewer.html
python app/pose_classifier.py        # live check of the model
```
Collect at least 5 rounds (change distance 40-70 cm, position, lighting between
rounds, press `n`), with all four classes in every round. The split is grouped by
round, so the accuracy reported is for a new session. Pose data trains on
rotation-invariant shape features. Full guide: `docs/WORKFLOW.md`.

## Test / analysis
```
python -m unittest discover -s tests    # StateLock unit tests
python tools/simulate_trigger_modes.py  # hold vs toggle, scripted noise
python tools/replay_recorded_takes.py   # classifier mistakes on recorded takes
```

## Controls
Press the keys anywhere on the viewer page, or click the matching buttons in its
camera panel (with `--window`, they also work in the OpenCV window).
- `t`: trigger mode. **hold** (default): a state lasts while its pose is held and
  fades back to Idle ~0.5 s after release. **toggle**: a state stays until another
  pose is held; open palm returns to Idle.
- `c`: re-capture the zero reference (it is captured automatically on entering Fleming)
- `0` `1` `2`: force a state
- `o`: show / hide the diagnostics overlay (scale, hand distance, thumb tilt)
- `l`: guided, self-stopping diagnostics recording (`debug_logs/`)
- `d`: flip depth sign (default +1)
- quit: **Quit tracker** (click twice) in the page, Ctrl+C in the terminal, or `q`
  in the OpenCV window

## Axes, state 1 (matches the linear-rail diagram)
| Finger | Axis | Color | Angle | Generator rule |
|---|---|---|---|---|
| Index | x (forward) | red | Roll | Field B |
| Middle | y (side) | green | Pitch | Current I |
| Thumb | z (up) | blue | Yaw | Motion v |

Rest pose (right hand): index at camera, thumb up, middle pointing left.
Physics check: predicted current = v x B (amber arrow).

## Pose priors (3D hand)
While a state is shown, the fingers its rule defines are drawn from a template
instead of from MediaPipe's joints, which are often guessed when those fingers
are hidden: Fleming's ring and pinky, and the wire grip's four fingers (with the
thumb laid along the wire). The palm stays tracked and the switch blends over
about 0.2 s. Display only: the arrows and the wire come from the finger
directions in `app/rotate.py`.

## Wire, state 2
Thumb = current I along the wire (green); curled fingers = magnetic field B (red
rings). Seen from the tip of I, B circles anticlockwise. When I points straight
at you, the 2D view adds the textbook front view (⊙ toward you, ⊗ away).
