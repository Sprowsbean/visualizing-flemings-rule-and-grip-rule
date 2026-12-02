# Visualizing Fleming's Rule and the Grip Rule with Real-Time Hand Tracking

*A webcam-only pipeline that recognises the hand pose and turns the student's own fingers into live electromagnetism vectors*

**Authors:** Prak Duongmongkol, Rath Chanputhearak, Phalla Rithnorinreach
[TODO: department, university, city, country, e-mail per author]

> Draft for the IEEE conference template. Every number comes from the project
> repository (`training/reports/`, `training/data/pose_data.csv`, `app/`).
> Items marked **[TODO]** need a fact only the team has. Check every reference
> against its source before submission.

---

## Abstract

Students often get the right-hand rules of electromagnetism wrong because a
textbook shows a static drawing of a hand. We present a system that turns the
student's own hand, seen by an ordinary webcam, into a live 3D diagram of
Fleming's generator rule and the right-hand grip rule. MediaPipe Hands supplies
21 landmarks per frame. A small multilayer perceptron (MLP) classifies the pose
(open palm, Fleming, wire grip or none) from 19 rotation-invariant shape
features. A separate geometric path estimates the 3D direction of each finger
from foreshortening and drives the vectors on screen. To stop false or
flickering changes, an entry gate checks each pose's definition and a
probabilistic state lock weighs each frame by how much it can be trusted. We
recorded our own dataset of 10,109 labelled frames over 8 sessions. Tested on
sessions it never saw, the MLP reached 79.1% accuracy, against 75.9% for an SVM
and a random forest and 68.7% for hand-written rules, and classifies a frame in
under 1 ms. The entry gate cut false state changes from 26 to 14 on 167
recorded takes. A state turns on about 0.3 s after the pose is made and stays
on while a finger is briefly hidden.

**Keywords:** hand tracking; MediaPipe; gesture recognition; multilayer
perceptron; physics education; Fleming's rule; electromagnetism visualization

---

## I. Introduction

**Background.** Fleming's right-hand (generator) rule relates three
perpendicular quantities: the motion of a conductor (thumb), the magnetic field
(index finger) and the induced current (middle finger). The right-hand grip
rule relates the current in a wire (thumb) to the circular magnetic field
around it (curled fingers). Both rules are taught with a hand, but explained
with flat pictures.

**Why this problem needs solving.**
- Students must imagine three perpendicular directions in 3D from a 2D drawing.
- A common mistake is using the left hand or swapping two fingers, and a static
  picture cannot tell the student they are wrong.
- Lab equipment that demonstrates induction is expensive; a webcam is not.

**Importance.** A system that reads the student's real hand can show the field,
current and motion arrows on the hand itself, compute the expected current
(v × B) and check whether the middle finger agrees. The same feedback loop works
in a classroom or at home with only a laptop.

**Objectives.**
1. Recognise, in real time, which rule the student is showing (Fleming, grip,
   or neither) from a single webcam.
2. Estimate where each finger points in 3D, including toward or away from the
   camera.
3. Draw the matching physics (B, I, v and the predicted current; or the wire
   and its field) on a live 3D hand.
4. Keep the display stable: no flicker between states and no false triggers
   from similar-looking hands.

---

## II. Literature Review

**Hand tracking.** MediaPipe Hands [1], built on the MediaPipe framework [2],
detects the palm and regresses 21 hand landmarks in real time on a CPU,
returning both image coordinates and approximate metric 3D coordinates. It made
markerless hand tracking practical without depth cameras or gloves.

**Hand gesture recognition.** Surveys of vision-based gesture recognition [3]
group methods into appearance-based and model/landmark-based approaches.
Landmark-based methods feed joint positions into classical classifiers such as
support vector machines [4], random forests [5] or neural networks. A common
problem is that raw coordinates change with hand position, size and
orientation, so the classifier must see every orientation in training.

**Filtering noisy input.** Interactive systems smooth jittery tracking with
adaptive low-pass filters such as the One Euro filter [6], which smooths
strongly when still and lightly when moving. For decisions that should not
flicker, hidden Markov model (HMM) filtering [7] accumulates evidence over time
instead of trusting each frame.

**Confidence of neural networks.** Modern neural networks are often
overconfident: their predicted probabilities are higher than their real
accuracy [8]. This matters when the probabilities feed a later decision.

**Gaps this project addresses.**
- Most gesture systems output a label; few map the 3D direction of *each
  finger* to physical vectors.
- MediaPipe's depth estimate is weak when a finger points at the camera, which
  is exactly the case the right-hand rules need.
- Occluded fingers are still returned with invented positions, so a classifier
  can flip its answer while the user holds the pose.
- [TODO: one or two studies on hand/AR-based visualization in physics or
  electromagnetism teaching, to support the educational motivation.]

---

## III. Datasets

**General description.** We recorded our own dataset with a collection tool we
wrote (`training/collect_poses.py`). Each sample is one webcam frame
(640 × 480 pixels) of a right hand, stored as MediaPipe's 21 image landmarks
(x, y, z) after normalisation (Section IV-A): 63 numbers, plus a class label and
the recording round. [TODO: number of people who recorded.]

**How the data was obtained.**
1. The recorder presses one key per class to start a take. A 2 s countdown lets
   the hand settle into the pose.
2. The tool saves 10 samples per second for 6 s: **60 samples per take**, then
   stops by itself.
3. During a take the recorder keeps the pose but slowly rotates the hand (thumb
   up, down, sideways, toward the camera), so each class covers many
   orientations.
4. After all classes, the recorder changes distance (40–70 cm), position or
   lighting and starts a new **round**.

The `none` class is mostly **near-misses**: a fist with the thumb tucked, peace
sign, L/gun, OK sign, and hands moving between poses.

**Sample size.** 10,109 samples, 8 rounds, about 168 takes.

*Table I. Classes and sample counts*

| Class | Pose | Samples |
|---|---|---|
| fleming | thumb, index and middle out at right angles; ring and pinky curled | 3,689 (36.5%) |
| wire_grip | fist with the thumb out | 2,820 (27.9%) |
| none | near-misses and transitions | 2,640 (26.1%) |
| open_palm | all five fingers out | 960 (9.5%) |

*Table II. Samples per round*

| Round | fleming | none | open_palm | wire_grip |
|---|---|---|---|---|
| 0 | 300 | 420 | 240 | 300 |
| 1 | 180 | 480 | 120 | 180 |
| 2 | 300 | 360 | 120 | 120 |
| 3 | 449 | 480 | 120 | 420 |
| 4 | 900 | 420 | 120 | 120 |
| 5 | 480 | 240 | 120 | 420 |
| 6 | 1,080 | 240 | 120 | 1,140 |
| 7 | 0 | 0 | 0 | 120 |

**Coverage of directions.** In the recorded Fleming frames the thumb points up
in 64%, down in 16%, sideways in 17% and toward the camera in 2%. For the wire
grip: up 51%, sideways 28%, down 16%, toward the camera 5%. The camera direction
is the least covered (Section V-C).

---

## IV. Proposed Methods

### A. Architecture overview

Each frame follows two paths that meet only at the output (Fig. 1):

- **What to show** (decision): landmarks → shape features → MLP → entry gate →
  state lock → state (Idle, Fleming or Wire).
- **How it moves** (geometry): landmarks → smoothing → 3D finger directions →
  rotation and angles.

A Python process (about 30 frames/s) does all perception and decisions and
serves the results as about 2 KB of JSON on `localhost:8000/rot`. A browser page
(Three.js, about 60 frames/s) polls it every 33 ms and draws the 3D hand and the
physics.

*Fig. 1. Pipeline: every function one frame passes through* → use
`docs/pipeline_graph.png`.

### B. Preprocessing

1. **Normalisation** (`normalize_landmarks`). Subtract the wrist so it becomes
   the origin, then divide by the largest on-screen palm span among seven palm
   point pairs:

   $$\tilde p_i = \frac{p_i - p_0}{S}, \qquad S = \max_{(a,b)} \lVert p_a - p_b \rVert_{xy}$$

   The maximum over seven spans stays stable when the hand points at the
   camera, where a single span collapses (a single span inflated features up
   to 94×; the maximum keeps the worst case at 1.4×).
2. **Smoothing.** The One Euro filter [6] (minimum cut-off 1.5 Hz, β = 20)
   steadies the 3D landmarks used by the geometry path.

### C. Shape features

`pose_shape_features` reduces the 63 numbers to **19 rotation-invariant
features**, built only from distances and angles between the hand's own parts:

- **4 curl ratios**, one per finger: $c = d(\text{tip}, \text{wrist}) / d(\text{PIP}, \text{wrist})$ (above 1 straight, below 1 curled)
- **4 reaches**: $d(\text{tip}, \text{knuckle})$ / palm
- **4 thumb features**: thumb-out (distance from the knuckle centre),
  distance to the index and pinky knuckles, thumb length
- **1 spread**: index tip to middle tip
- **6 cosines**: between thumb, index and middle, and of each against the palm
  axis

**Reason.** Raw coordinates change when the hand turns. With one thumb
direction held out of training, a wire grip pointing left was recognised 29% of
the time from coordinates and 91% from shape features.

### D. Pose classifier

A multilayer perceptron with one hidden layer:

$$\hat y = \mathrm{softmax}\big(W_2\,\mathrm{ReLU}(W_1 \tilde f + b_1) + b_2\big)$$

with 19 inputs (standardised to mean 0, variance 1), 64 hidden ReLU units and 4
outputs. It is trained with log loss (cross-entropy) plus an L2 penalty
(α = 10⁻⁴), using Adam [9] (learning rate 0.001, batch size 200).

**Reason.** It was the most accurate of the three candidates on unseen
sessions (Section V-C) and fast enough for real time.

### E. Entry gate

A pose may only *start* if its defining fingers are in place; otherwise its
probability is moved to `none`. The pose currently shown is never gated.

| Pose | Condition to start |
|---|---|
| Fleming | index curl > 1.0, middle curl > 0.7, ring curl < 1.15, thumb-out > 0.6 |
| Wire grip | index curl < 1.05, middle curl < 1.0, thumb-out > 0.7 |

**Reason.** Look-alike hands (tucked fist, peace sign) fooled the classifier
with high confidence; confidence or margin thresholds blocked under 13% of
them.

### F. Frame reliability

Each frame gets a trust score $r \in [0, 1]$, the product of five factors
(each between 0.2 and 1): palm seen edge-on, occlusion of a needed finger,
landmark jitter between frames, hand at the frame border, and MediaPipe's
handedness score.

**Reason.** MediaPipe returns invented positions for hidden fingers, which made
the classifier answer `none` with full confidence on a valid pose.

### G. State lock

An HMM forward filter [7] keeps a belief $b = (b_\text{idle}, b_\text{fleming}, b_\text{wire})$:

$$b_t \propto \big((1-3\lambda)\,b_{t-1} + \lambda\big) \odot \ell_t^{\,0.3\,r_t}$$

where $\ell_t$ is how well the frame's (gated) probabilities fit each state,
$\lambda = 0.01$ is a small leak, and the exponent weakens untrusted frames. A
state starts at $b \ge 0.8$ and ends at $b \le 0.35$ (hysteresis). Frames with
$r < 0.35$ are ignored for up to 2 s, so the state freezes instead of flipping.

### H. Finger directions (geometry path)

MediaPipe's depth is unreliable, but its bone lengths are good. We estimate
depth from **foreshortening**. The median ratio of on-screen to true bone length
gives pixels per metre $s$ and the hand distance $Z_0 = f_{px}/s$ (pinhole
model [10], $f_{px} = 0.85 \times$ image width). For each finger of true length
$L$ and on-screen length $\ell$ (converted to metres):

$$\theta = \arccos(\ell / L)$$

is its tilt out of the image plane. The on-screen direction comes from the
image, and the sign (toward or away) from MediaPipe. Tilts under 15° are
treated as flat.

### I. Visualization

- **Fleming:** index = B, middle = I, thumb = v. The arrows snap to the nearest
  of 48 perpendicular axis sets. The predicted current
  $\vec I_\text{pred} = \vec v \times \vec B$ is drawn in amber, and the angle
  between it and the middle finger gives the verdict (match below 25°, wrong
  hand above 155°).
- **Grip rule:** the thumb snaps to the nearest of 6 axes and becomes a wire.
  Three field rings circle it, fading with radius as $B = \mu_0 I / (2\pi r)$.
- **3D hand:** a rigged hand model follows the palm. The fingers the rule
  defines are drawn from a fist template, because those curled fingers are the
  ones MediaPipe tracks worst.

---

## V. Experiments and Results

### A. Experimental setup

- **Hardware:** [TODO: laptop CPU, RAM, webcam model]; webcam at 640 × 480.
- **Software:** Windows 11, Python 3.11.9, MediaPipe 0.10.14, OpenCV 4.10,
  scikit-learn 1.5.1 [12], Three.js in the browser.

**Training procedure.**
- **Split by session, not by frame.** Frames in one take are near-copies, so a
  random split would leak them into the test set. Two whole rounds (1 and 5:
  2,220 samples) are held out for testing; the model trains on the other six
  (7,889 samples).
- **Cross-validation:** 5 folds on the training rounds, also grouped by round.
- **Validation for fine-tuning:** none. No hyperparameter search was done; all
  models use scikit-learn defaults except the settings below.
- **Epochs:** only the MLP trains in epochs. It runs up to 2000 epochs and stops
  when training loss improves by less than 10⁻⁴ for 10 epochs in a row: 240
  epochs on the training rounds. The final model is retrained on all 10,109
  samples (390 epochs).

*Table III. Models compared*

| Model | Settings |
|---|---|
| SVM [4] | RBF kernel, C = 10, standardised inputs, Platt probabilities [11] |
| Random forest [5] | 100 trees, other settings default |
| MLP | 1 hidden layer of 64 ReLU units, Adam, standardised inputs |
| Rule baseline | hand-written finger checks, no training |

### B. Evaluation protocols

| Metric | Why |
|---|---|
| Accuracy on unseen rounds | the main question: does it work in a new session? |
| Precision, recall, F1 per class | classes are unbalanced (open palm is 9.5%) and the costly mistake is a false Fleming or wire |
| Log loss | the state lock uses the probabilities, so their honesty matters, not only the top label |
| Latency per frame | must fit inside a 33 ms camera frame |
| False starts / missed poses on 167 recorded takes | what the user actually sees: wrong state changes, not wrong frames |
| State timing (on, off, under occlusion) | responsiveness and stability of the display |

### C. Results

*Table IV. Model comparison (test = unseen rounds 1 and 5)*

| Model | Test accuracy | CV accuracy | Test log loss | Latency |
|---|---|---|---|---|
| SVM | 75.9% | 86.0% ± 6.4% | 1.265 | 0.87 ms |
| Random forest | 75.9% | 85.7% ± 8.4% | **0.836** | 14.2 ms |
| **MLP** | **79.1%** | 86.0% ± 7.2% | 2.165 | 0.98 ms |
| Rule baseline | 68.7% | n/a | n/a | 0.31 ms |

*Table V. Per-class results on unseen rounds*

| Class | MLP precision | MLP recall | MLP F1 | Rules precision | Rules recall |
|---|---|---|---|---|---|
| open_palm | 1.00 | 1.00 | 1.00 | 0.89 | 1.00 |
| wire_grip | 0.88 | 0.94 | 0.91 | 0.75 | 0.85 |
| fleming | 0.65 | 0.79 | 0.72 | 0.71 | 0.47 |
| none | 0.79 | 0.59 | 0.68 | 0.55 | 0.64 |
| **macro average** | 0.83 | 0.83 | **0.83** | 0.73 | 0.74 |

*Table VI. MLP confusion matrix on unseen rounds (rows = true class)*

| | fleming | none | open_palm | wire_grip |
|---|---|---|---|---|
| fleming | **524** | 94 | 0 | 42 |
| none | 262 | **424** | 0 | 34 |
| open_palm | 0 | 0 | **240** | 0 |
| wire_grip | 15 | 18 | 0 | **567** |

*Fig. 2* → `training/reports/confusion_matrix_pose_data_mlp.png`.

**System-level results.**
- **Entry gate:** on 167 recorded takes, false starts fell from 26 to 14; missed
  poses rose from 5 to 8.
- **State timing:** a pose turns on about 0.3 s after it is made and off about
  0.2 s after release.
- **Occlusion:** in a scripted test of the state lock, a finger hidden for 0.7 s
  (trust 0.2) left Fleming on; without the trust score the state dropped out
  for about 0.7 s.

*Fig. 3* → [TODO: screenshot of the viewer in Fleming and in Wire mode].

**Discussion.**
- **The MLP is the best classifier** on unseen sessions: 3.2 points above the
  SVM and random forest and 10.4 points above hand-written rules, at under 1 ms
  per frame. The random forest is 14× slower.
- **Open palm is solved** (240/240), and it is never confused with `none`.
- **The main error is `none` read as Fleming** (262 of 720 `none` frames): peace
  signs and L/gun hands share Fleming's straight index and middle fingers. This
  is why Fleming has the strictest entry gate and why the state lock waits for
  several agreeing frames.
- **Overfitting and overconfidence.** All models fit the training rounds almost
  perfectly (training log loss 0.002–0.009) but not new rounds (0.84–2.17). The
  MLP has the best accuracy but the worst log loss: when it is wrong it is
  confidently wrong, as reported for modern networks [8]. Traced epoch by epoch,
  its test log loss is lowest at epoch 4 (0.58) and then rises while accuracy
  stays at 76–80%.
- **Gap between cross-validation (86%) and test (79%)**: the two test rounds are
  harder than average, and accuracy varies by ±6–8 points between rounds. More
  rounds are needed for a tighter estimate.

---

## VI. Conclusion

**Summary.** We built a webcam-only system that recognises Fleming's rule and
the grip rule from the student's own hand and draws the matching physics on a
live 3D hand. Rotation-invariant shape features and a small MLP reach 79.1%
frame accuracy on unseen sessions, and an entry gate plus a trust-weighted
state lock turn that into stable state changes.

**Final thoughts.** Most of the stability comes from treating each frame as
evidence rather than as a decision: the per-frame classifier is imperfect, but
the gate, the trust score and the belief filter hide most of its errors from
the user.

**Future work.**
- Stop MLP training early (about 5–10 epochs) or raise L2 regularisation, using a
  validation split grouped by round, and calibrate the probabilities (for
  example temperature scaling [8]).
- Record more rounds from more people, with dedicated takes pointing at the
  camera, and test the final model on a new round.
- Grouped hyperparameter search for all three models.
- Evaluate on continuous recordings with a ground-truth timeline (false starts
  per minute, drops per hold, latency).
- A user study with students: do they make fewer right-hand-rule mistakes?

---

## Acknowledgment

(Optional) [TODO: course name, instructor, anyone who helped record data.]

---

## References

> Verify each entry (authors, venue, year, pages) against the original before
> submission.

[1] F. Zhang, V. Bazarevsky, A. Vakunov, A. Tkachenka, G. Sung, C.-L. Chang, and M. Grundmann, "MediaPipe Hands: On-device real-time hand tracking," arXiv:2006.10214, 2020.

[2] C. Lugaresi et al., "MediaPipe: A framework for building perception pipelines," arXiv:1906.08172, 2019.

[3] S. S. Rautaray and A. Agrawal, "Vision based hand gesture recognition for human computer interaction: A survey," *Artificial Intelligence Review*, vol. 43, no. 1, pp. 1–54, 2015.

[4] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.

[5] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[6] G. Casiez, N. Roussel, and D. Vogel, "1€ filter: A simple speed-based low-pass filter for noisy input in interactive systems," in *Proc. ACM CHI*, 2012, pp. 2527–2530.

[7] L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," *Proc. IEEE*, vol. 77, no. 2, pp. 257–286, 1989.

[8] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.

[9] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. ICLR*, 2015.

[10] R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge, U.K.: Cambridge Univ. Press, 2004.

[11] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, MIT Press, 1999.

[12] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[13] [TODO: a physics textbook for Fleming's rule and the grip rule, and a study on visualization in physics education.]

---

## Figures and tables checklist

| Item | Source |
|---|---|
| Fig. 1 pipeline | `docs/pipeline_graph.png` |
| Fig. 2 confusion matrix | `training/reports/confusion_matrix_pose_data_mlp.png` |
| Fig. 3 viewer screenshots | [TODO: capture Fleming and Wire mode] |
| Tables I–II dataset | Section III (from `training/data/pose_data.csv`) |
| Tables III–VI results | Section V (from `training/reports/model_comparison_pose_data.txt`) |
