# Workflow: collect data → train → test → run

This guide takes you from no data to the working three-state hand viewer.
Follow the steps in order. Every command runs from the project folder (the cloned `visualizing-flemings-rule-and-grip-rule` folder).

```
STEP 1  setup                 once
STEP 2  collect data          training/collect_poses.py    -> training/data/pose_data.csv
STEP 3  check the data        (quick look)
STEP 4  train                 training/train_classifier.py -> app/models/pose_model.pkl + report
STEP 5  test the model live   pose_classifier.py
STEP 6  run the viewer        rotate.py             -> http://localhost:8000
STEP 7  compare hold / toggle (for the report)
```

The classifier only decides **which state** to show (Idle, Fleming or Wire).
Arrows, angles and the wire still follow your fingers through finger tracking, so
the classifier never moves anything.

---

## STEP 1 — Setup (once)

```
venv\Scripts\activate
pip install -r requirements.txt
```

Check that everything works before you collect:

```
python -m unittest discover -s tests
```

You should see `OK`.

**Your space:** a webcam at about face height, your **right hand** 40–70 cm from
the camera, decent light, and a plain background if you can.

---

## STEP 2 — Collect data

```
python training/collect_poses.py
```

A camera window opens. **Click it once** so it receives your key presses. The
counters on screen prove that a key registered.

Watch `docs/collect_guide.mp4` first (75 s). It shows the whole process.

### Keys

| Key | Does |
|---|---|
| `p` | record **open_palm** |
| `f` | record **fleming** |
| `g` | record **wire_grip** |
| `x` | record **none** (near-misses) |
| `h` | next variation for the current class (yellow text on screen) |
| `n` | start a **new round** (after you change the setup) |
| `SPACE` | stop recording early |
| `q` / `ESC` | quit and save |

### How one take works

1. Get into the pose shown in the yellow variation text.
2. Press the class key, for example `f`.
3. **GET READY** counts down 2 s. Hold the pose.
4. **REC** records 60 samples over 6 s, then stops by itself.
5. Press `h` for the next variation, then press the key again.

Only your right hand is saved. If you see "LEFT hand – not saved", switch hands.

### The four classes and their variations

Record **every variation in every round**. Press `h` to cycle through them.

| Class | Key | Target | Variations |
|---|---|---|---|
| **open_palm** | `p` | 200 | fingers spread · fingers together · back of the hand to the camera · fingers pointing sideways or down · tilted with a relaxed curl |
| **fleming** | `f` | 300 | index at the camera, thumb up · index up · index left or right · **thumb down** · middle finger at the camera · thumb at the camera · loose (~70°, not a perfect 90°) · **slowly rotate while recording** |
| **wire_grip** | `g` | 250 | thumb up · thumb down · thumb left or right · thumb toward the camera · knuckles or palm side facing the camera · **holding a real pen as the wire** · tight vs loose grip · **slowly rotate** |
| **none** | `x` | 400 | **fist with the thumb tucked in** · thumb half out · peace sign · L/gun (index + thumb) · pointing · half-open hand · OK / pinch / rock sign · **moving between poses** |

**The three variations that matter most:**
1. **Fleming while slowly rotating.** The viewer is for rotating your hand. If the
   model never sees awkward angles, the state drops out while you explore.
2. **A fist with the thumb tucked in, labelled none.** It is the closest look-alike
   to wire_grip. Without it, any fist will trigger the wire.
3. **Thumb down and the sideways versions.** Without them the model learns that
   "thumb up" is part of the pose.

**Label by what you are trying to do.** A slightly sloppy Fleming is still
`fleming`. A different shape, such as a peace sign, is `none`.

### Rounds

A **round** is one setup. Between rounds, change at least one thing, then press `n`:

| Round | Distance | Hand position in frame | Light |
|---|---|---|---|
| 0 | ~40 cm | centre | normal room |
| 1 | ~55 cm | left side | normal room |
| 2 | ~70 cm | right side | dim |
| 3 | ~55 cm | high in the frame | window / backlight |
| 4 | ~45 cm | low in the frame | bright |
| 5+ (optional) | any | any | another room, another background, sleeve on/off |

**Collect at least 5 rounds, and all four classes in every round.** Training tests
on whole rounds the model has never seen. If a class is missing from a round, it
can't be tested in that round.

One round is about 2 takes per variation, so roughly 8–12 minutes. You don't have to
do it all at once. Each run of `training/collect_poses.py` continues the same file and
starts a new round number.

### Tracking sheet (optional, copy into your notes)

```
Round | distance | position | light | open_palm | fleming | wire_grip | none | notes
  0   |          |          |       |           |         |           |      |
  1   |          |          |       |           |         |           |      |
  2   |          |          |       |           |         |           |      |
  3   |          |          |       |           |         |           |      |
  4   |          |          |       |           |         |           |      |
```

---

## STEP 3 — Check the data

When you quit, the collector prints the samples per class and the number of rounds,
plus warnings such as "only one round" or "class X has few samples". Fix any
warnings before training.

To see the counts per round:

```
python -c "import pandas as pd; d=pd.read_csv('training/data/pose_data.csv'); print(pd.crosstab(d['round'], d['label']))"
```

Every row (round) should have a number in every column (class).

> If the collector refuses to start with "columns do not match", an old-format
> `training/data/pose_data.csv` is there. Rename or move it.

---

## STEP 4 — Train

```
python training/train_classifier.py
```

It trains **SVM, Random Forest and MLP**. It scores each one on whole held-out
rounds and scores the **rule baseline** (hand-written finger checks) on the same
rounds. Then it saves the best model.

| File created | What it is |
|---|---|
| `app/models/pose_model.pkl` | the saved model, refit on all rounds. `app/rotate.py` loads this |
| `training/reports/model_comparison_pose_data.txt` | the comparison table and per-class reports, for your write-up |
| `training/reports/confusion_matrix_pose_data_*.png` (svm, random, mlp, rules) | which class gets mistaken for which |

### How to read the results

- **Test acc** is accuracy on rounds the model never saw. That is the honest number.
  It will be lower than a random split would give, and that's expected.
- **CV acc** is the cross-validation average over rounds. A large ± means it depends
  heavily on which round is held out, so collect more varied rounds.
- **Latency** must stay well under 33 ms (one frame at 30 fps). Expect under 1 ms
  for SVM and MLP.
- **Rule baseline** is what you'd get without training. The gap between it and the
  trained models is your main result.
- **Confusion matrix:** check these two cells first:
  - `none` predicted as `wire_grip`: collect more thumb-tucked fists as `none`.
  - `fleming` predicted as `none`: collect more Fleming while rotating, and at
    awkward angles.

If it warns **"only 1 collection round"**, it saves an unevaluated model and
reports no accuracy. Collect more rounds and train again.

---

## STEP 5 — Test the model live

```
python app/pose_classifier.py
```

| On screen | Meaning |
|---|---|
| `raw: fleming (0.93)` | top class and confidence this frame |
| bars | probability of each class |
| `state: 1 Fleming` | what the viewer would show |
| yellow bar `-> Wire` | a switch is building up |
| `fade` | below 1.0 means the pose was released and the state is fading |

Press `t` to try **toggle** mode, and `ESC` to quit.

**Checklist:**
- [ ] Each of the 3 poses reaches its state in about 0.3–0.5 s
- [ ] A fist with the thumb tucked in reads `none` and does **not** start Wire
- [ ] A peace sign reads `none` and does **not** start Fleming
- [ ] Rotating slowly in Fleming keeps state 1
- [ ] Relaxing the hand returns to state 0 within about 0.5 s (hold mode)

If a check fails, collect **another round** focused on that pose or near-miss,
then go back to STEP 4.

---

## STEP 6 — Run the viewer

```
python app/rotate.py
```

The browser opens at http://localhost:8000. The camera view, with the tracker's
HUD drawn on it, is in a panel on the left of the page; the 3D scene is beside it.
Press the keys anywhere on the page or click the panel's buttons. Add `--window`
to also open the separate OpenCV camera window.

| Key (in the page) | Does |
|---|---|
| `t` | trigger mode: **hold** (default) / **toggle** |
| `c` | re-capture the zero reference for roll/pitch/yaw (state 1) |
| `0` `1` `2` | force a state (for demos) |
| `d` | flip depth sign if toward/away looks reversed |
| `o` / `l` | diagnostics overlay on the camera picture / guided diagnostics recording |
| quit | **Quit tracker** in the panel (click twice), or Ctrl+C in the terminal |

What you should see:
- **Idle:** the plane and the hand, nothing else.
- **Fleming** (thumb + index + middle out): B / I / v arrows, the amber v × B arrow,
  and roll/pitch/yaw starting from 0 on entry.
- **Wire** (fist, thumb out): a wire through your fist along your thumb, a green I
  arrow, and red B rings circling anticlockwise as seen from the tip of I.
  Point your thumb down and everything reverses.
- **Switch to 2D** (button): the textbook diagram for the current state.

If `app/models/pose_model.pkl` is missing, the viewer stays in Idle and says so. Train first,
or use `0`/`1`/`2`.

**Optional, standalone .exe:** run `build_exe.bat`. It bundles `app/` only (viewer, model,
hand model). A `pose_model.pkl` next to `rotate.exe` overrides the bundled one.

---

## STEP 7 — Compare hold vs toggle (for the report)

**Simulation** (no camera needed):
```
python tools/simulate_trigger_modes.py
```
This shows entry time, drop-outs and linger time for both modes on scripted,
noisy input.

**Live:** in `app/rotate.py`, do the same tasks in each mode (press `t` to switch):
1. Fleming, slowly rotate through every angle for 30 s.
2. Fleming, then wire, then relax.
3. Five quick accidental poses (each under 0.3 s).

Write down for each mode:
- **unwanted drops:** the state ended while you still held the pose
- **unwanted stays:** the state stayed after you stopped
- how it felt

---

## Tuning (only if needed)

The state logic is a sticky belief filter in `app/state_lock.py`. Each frame moves
a belief over {idle, Fleming, wire}; a state starts at `ENTER_BELIEF` and is given
up at `LEAVE_BELIEF`. Frames the tracker flags as unreliable (occluded finger, palm
edge-on, hand mid-move) weigh less, and below `FREEZE_BELOW` the state freezes.

| Setting | Default | Raise it if… | Lower it if… |
|---|---|---|---|
| `EVIDENCE_WEIGHT` | 0.3 (~8 frames to enter) | states react too slowly | brief poses trigger states |
| `LEAK` | 0.01 | a state feels stuck | the state flickers |
| `ENTER_BELIEF` | 0.8 | wrong states start by accident | real poses are slow to start |
| `LEAVE_BELIEF` | 0.35 | the state lingers after you stop | the state drops during short misreads |
| `STAY_CONF` | Fleming 0.3, Wire 0.4 | the state lingers after you stop | the state drops while you rotate |
| `NONE_FITS` | Fleming 0.22, Wire 0.12 | it releases too fast | it lingers too long after release |
| `FREEZE_BELOW` | 0.35 | the state changes while the hand is hidden | the state feels stuck when you rotate |
| `FREEZE_MAX_SEC` | 2.0 | the state drops during long occlusions | a hidden hand holds the state too long |

A pose can only **start** when its defining fingers are in place
(`pose_entry_gates` in `app/hand_tracking.py`): Fleming needs index and middle out,
ring curled and the thumb out; the wire needs index and middle curled and the thumb
out. Staying in a state is never gated.

After changing any of these, run `python -m unittest discover -s tests` and
`python tools/simulate_trigger_modes.py` again.

---

## For the report

- **Dataset:** samples per class and per round (STEP 3 command), and the variations used.
- **Method:** 19 hand-shape features (finger curl, thumb extension, angles
  between fingers; `hand_tracking.pose_shape_features`) computed from the 63
  normalized landmarks. Unlike raw coordinates they do not change when the hand
  turns: a wire grip with the thumb pointing left, never seen in training, was
  recognised 88-91% of the time vs 29% from raw coordinates. Train/test split
  grouped by round; SVM vs Random Forest vs MLP vs the rule baseline.
  Also tested and rejected: rotating the coordinates into a hand frame (3D or
  in-plane) scored lower than raw coordinates.
- **Results:** `training/reports/model_comparison_pose_data.txt` and the confusion-matrix images.
- **System:** the classifier picks the state, finger tracking does the motion;
  hold vs toggle results from STEP 7.
- **Limits:** right hand only. Accuracy is for your own hand and setup, unless you
  collect from more people.

## Troubleshooting

| Problem | Fix |
|---|---|
| Counters don't move when you press keys | click the camera window first |
| "LEFT hand – not saved" | use your right hand (or MediaPipe misread it, so turn the hand slightly) |
| Collector: "columns do not match" | an old `training/data/pose_data.csv` is there, so move it away |
| Trainer: "only 1 collection round" | press `n` between setups and collect more rounds |
| Viewer: "Tracker not running" | start `python app/rotate.py` and keep it running |
| Viewer stuck in Idle | `app/models/pose_model.pkl` is missing (STEP 4), or press `1`/`2` to force |
| Wire triggers on any fist | more `none` takes of a thumb-tucked fist, then retrain |
| Fleming drops while rotating | more Fleming "slowly rotate" takes, then retrain |
| Arrows point toward/away the wrong way | press `d` in the viewer page |
| Viewer: camera panel says "No camera picture" | the tracker is starting or stopped; it reconnects by itself within 2 s of rotate.py running |
