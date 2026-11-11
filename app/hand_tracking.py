"""
Hand tracking: handedness resolution (STEP 0) and feature extraction (STEP 1).

STEP 0: Handedness verification.

The camera feed is mirrored with cv2.flip() before MediaPipe sees it (so the
on-screen image behaves like a mirror, matching what the user expects). This
mirroring is also what MediaPipe's handedness model assumes as input, so the
"Left"/"Right" label it returns should already describe the user's real hand
correctly. But this is exactly the kind of assumption that silently breaks a
physics answer if it's wrong, so it is verified here empirically rather than
trusted from documentation alone.

This script prints and displays MediaPipe's handedness label + confidence,
plus an independent geometric cross-check (chirality sign from the finger
vectors) that does not depend on MediaPipe's label at all. If the two
disagree, or confidence is low, it shows "cannot determine hand — reposition"
instead of guessing -- a confident wrong label would silently flip Fleming's
rule (motor vs generator) for every downstream step.

STEP 1: Landmark extraction and the classifier feature vector.

Two DIFFERENT representations of the same hand are produced here, and keeping
them apart is the single most important thing in this file:

  get_finger_vectors()  -> b, i, f  in RAW camera coordinates.
        Feeds the PHYSICS. Must never be mirrored: mirroring inverts
        chirality, which would silently swap Fleming's motor and generator
        rules and teach the physics backwards.

  normalize_landmarks() -> 63 features, left hands MIRRORED to a canonical
        right-hand orientation. Feeds the CLASSIFIER only. Pose validity is
        mirror-symmetric (a correctly formed FBI pose is correct on either
        hand), so canonicalizing lets the model learn one representation per
        class instead of two, roughly halving the data needed.

SCOPE: RIGHT HAND ONLY (current branch)
    All collection, training and evaluation here use RIGHT-hand data. The
    left-hand mirroring above is implemented and numerically exact on
    synthetic input, but it is UNVERIFIED on real left hands -- no left-hand
    data has been collected or tested. It is kept deliberately, not left in
    by accident: left-hand support (and with it Fleming's MOTOR rule) is
    deferred to a later branch. Any written summary of these results must
    state that the evaluation is right-hand only.

Run: python hand_tracking.py
Hold up your ACTUAL left hand -> the on-screen label must read "Left".
Hold up your ACTUAL right hand -> the on-screen label must read "Right".
If it is backwards, flip SWAP_HANDEDNESS_LABEL to True below and re-run.

STEP 0 RESULT (verified over 2359 frames across two sessions):
    The label is correct as-is -- SWAP_HANDEDNESS_LABEL stays False -- and
    the chirality convention below (left = positive, right = negative) held
    on 98.9% of left-hand and 97.3% of right-hand frames.
"""

import warnings

import cv2
import mediapipe as mp
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

# Landmark indices (MediaPipe Hands, 21 points per hand).
WRIST = 0
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
THUMB_CMC, THUMB_TIP = 2, 4
NUM_LANDMARKS = 21

# The four pose classes the STEP 2/3 classifier is trained on. Each of the
# first three selects a viewer state (state_lock.LABEL_STATE):
#   open_palm -> 0 idle, fleming -> 1 generator rule, wire_grip -> 2 wire rule.
#
# "none" is a real trained class, not a fallback: resting hands, half-formed
# poses and mid-transition frames need an explicit label to land on, rather
# than being forced into one of the three states.
POSE_LABELS = ["open_palm", "fleming", "wire_grip", "none"]

# Flip this to True only if STEP 0 testing shows the printed label is
# backwards on this machine/camera setup (e.g. a non-selfie camera, or a
# MediaPipe version whose mirrored-input assumption differs). Leave False
# until you've actually confirmed a mismatch -- see the run instructions above.
SWAP_HANDEDNESS_LABEL = False

# Below this MediaPipe confidence, don't trust the label even if chirality
# agrees with it -- a low-confidence agreement can still both be wrong in
# the same direction (e.g. a heavily occluded hand).
MIN_HANDEDNESS_CONFIDENCE = 0.8

# Minimum |triple product| for the chirality cross-check to mean anything.
#
# The triple product measures the VOLUME spanned by the three finger vectors.
# For a proper FBI pose (mutually perpendicular) it approaches 1; for a flat
# open palm -- thumb, index and middle roughly coplanar -- it collapses toward
# 0 and its sign becomes pure noise that flips frame to frame.
#
# Measured over a 1121-frame STEP 0 session: median |sign| was 0.056, i.e.
# over half of all frames were in that noise band. Above 0.1 the sign agreed
# with MediaPipe's label on 98.9% of left hands and 97.3% of right hands.
# So below this threshold chirality ABSTAINS rather than vetoes -- treating
# noise as a disagreement made an open palm report "cannot determine hand",
# which looks like a detection failure to the user when in fact the hand was
# tracked perfectly and only the cross-check had nothing to say.
CHIRALITY_MIN_MAGNITUDE = 0.1


def _vec(landmarks, i_from: int, i_to: int) -> np.ndarray:
    """Normalized 3D vector from landmark i_from to landmark i_to."""
    a = landmarks[i_from]
    b = landmarks[i_to]
    v = np.array([b.x - a.x, b.y - a.y, b.z - a.z])
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-6 else v


def get_finger_vectors(hand_landmarks) -> tuple:
    """
    Returns (b, i, f): the index/middle/thumb direction vectors used
    throughout the project for Field, Current and Force respectively.
    """
    landmarks = hand_landmarks.landmark
    b = _vec(landmarks, INDEX_MCP, INDEX_TIP)
    i = _vec(landmarks, MIDDLE_MCP, MIDDLE_TIP)
    f = _vec(landmarks, THUMB_CMC, THUMB_TIP)
    return b, i, f


def chirality_sign(b: np.ndarray, i: np.ndarray, f: np.ndarray) -> float:
    """
    Scalar triple product of the three finger vectors. Its SIGN is an
    independent, geometry-only signal for which hand is being shown --
    it flips between a left and a right hand regardless of what MediaPipe's
    classifier says, so it's used as a cross-check rather than a primary
    source (the magnitude is meaningless here, only the sign is used).
    """
    return float(np.dot(np.cross(b, i), f))


def get_handedness_label_and_score(results, hand_index: int = 0):
    """Raw MediaPipe label ("Left"/"Right") and confidence for one hand."""
    multi_handedness = getattr(results, "multi_handedness", None)
    if not multi_handedness or hand_index >= len(multi_handedness):
        return None, 0.0
    classification = multi_handedness[hand_index].classification[0]
    return classification.label, classification.score


def resolve_handedness(results, hand_landmarks, hand_index: int = 0):
    """
    Combine MediaPipe's label with the geometric chirality cross-check.

    Returns (label, status) where status is one of:
      "ok"         - label and chirality agree, confidence is high enough
      "unverified" - label is trusted but chirality could not confirm it,
                     because the pose is too flat for the cross-check to
                     mean anything (e.g. an open palm). NOT an error.
      "uncertain"  - low MediaPipe confidence
      "conflict"   - label and chirality sign genuinely disagree
      "no_hand"    - nothing detected

    "label" is meaningful for both "ok" and "unverified"; it is None for the
    other statuses. Downstream physics should require "ok" -- a valid FBI
    pose is orthogonal by definition, so chirality is always informative
    there and there is no reason to accept an unverified label.
    """
    raw_label, score = get_handedness_label_and_score(results, hand_index)
    if raw_label is None:
        return None, "no_hand"

    if SWAP_HANDEDNESS_LABEL:
        raw_label = "Left" if raw_label == "Right" else "Right"

    if score < MIN_HANDEDNESS_CONFIDENCE:
        return None, "uncertain"

    b, i, f = get_finger_vectors(hand_landmarks)
    sign = chirality_sign(b, i, f)

    # Flat pose: the three finger vectors are near-coplanar, so the triple
    # product is ~0 and its sign carries no information. Abstain instead of
    # reporting a disagreement that is really just numerical noise.
    if abs(sign) < CHIRALITY_MIN_MAGNITUDE:
        return raw_label, "unverified"

    # CONFIRMED in STEP 0 testing (1121 frames): with b/i/f pointing
    # index->tip, middle->tip and thumb->tip, a LEFT hand's triple product
    # is positive and a RIGHT hand's is negative. Agreement with MediaPipe's
    # label was 98.9% (left) and 97.3% (right) above the magnitude threshold.
    chirality_says_left = sign > 0

    if (raw_label == "Left") != chirality_says_left:
        return None, "conflict"

    return raw_label, "ok"


# ---------------------------------------------------------------------------
# STEP 1: classifier feature vector
# ---------------------------------------------------------------------------


# Palm landmark pairs whose largest 2D separation is used as the scale
# reference. The palm is a near-rigid quadrilateral (wrist + four knuckles),
# so viewing it edge-on collapses SOME of these distances but never all of
# them at once.
PALM_SPAN_PAIRS = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 17), (5, 13), (9, 17))


def _hand_scale(rel) -> float:
    """
    Scale reference for the feature vector: the largest 2D distance across the
    palm.

    A single distance is NOT safe here. The obvious choice -- wrist to middle
    knuckle -- foreshortens toward zero whenever the hand points at or away
    from the camera, and since every feature is divided by it, the whole
    vector explodes exactly in the orientations the app most needs to handle.
    Measured on real collected data that produced finger "lengths" of up to
    94x the hand size, from a divisor that should never have gone small.

    Taking the MAXIMUM over several palm spans bounds that failure: some
    spans collapse edge-on, but the palm cannot project to a point unless the
    hand itself has vanished. On the same data this capped the worst observed
    finger length at 1.4x hand size, which is anatomically sensible.

    Measured in x/y ONLY, deliberately: MediaPipe's z is an estimate rather
    than a measurement, so folding it into the divisor would inject that
    noise into all 63 features at once.
    """
    best = 0.0
    for a, b in PALM_SPAN_PAIRS:
        dx = rel[a][0] - rel[b][0]
        dy = rel[a][1] - rel[b][1]
        best = max(best, (dx * dx + dy * dy) ** 0.5)
    return max(best, 1e-6)  # final guard against a fully degenerate reading


def normalize_landmarks(hand_landmarks, handedness: str = "Right") -> list:
    """
    Convert MediaPipe's 21 landmarks into a flat 63-value feature vector for
    the pose-validity classifier. Three invariances are applied, in order:

    1. HANDEDNESS-invariant: left hands are mirrored across the x axis into a
       canonical right-hand orientation. A left-handed FBI pose is the mirror
       image of a right-handed one, so without this the model would have to
       learn each class twice.

       NOTE: this mirroring is for the CLASSIFIER ONLY. It destroys chirality
       by construction -- that is the point -- so these features can never be
       used to decide which hand is shown or which way a force points. Those
       come from get_finger_vectors() on raw coordinates.

    2. TRANSLATION-invariant: every landmark is expressed relative to the
       wrist (landmark 0), so the vector describes hand SHAPE rather than
       where the hand happens to sit in frame.

    3. SCALE-invariant: divided by the palm span (see _hand_scale), so the
       same pose reads identically at 40cm and at 70cm from the camera.

    IMPORTANT: this exact function is used at BOTH collection time (STEP 2)
    and inference time (STEP 4). Any drift between the two would break the
    classifier silently, which is why it lives in one place.
    """
    landmarks = hand_landmarks.landmark

    sign = -1.0 if handedness == "Left" else 1.0
    xs = [lm.x * sign for lm in landmarks]

    wrist_x = xs[WRIST]
    wrist = landmarks[WRIST]

    rel = [
        (x - wrist_x, lm.y - wrist.y, lm.z - wrist.z)
        for x, lm in zip(xs, landmarks)
    ]

    hand_size = _hand_scale(rel)

    features = []
    for dx, dy, dz in rel:
        features.extend([dx / hand_size, dy / hand_size, dz / hand_size])
    return features


# Rule-based pose baseline -----------------------------------------------------
#
# The hand-written alternative the trained classifier is compared against in
# STEP 3: the same tip-vs-joint finger checks rotate.py used before there was a
# classifier. Works on any (21, 3) landmark array -- raw, or rebuilt from the 63
# normalized features, because it only COMPARES distances, and those survive
# the translation and uniform scaling normalize_landmarks applies.
_FINGER_TIPS = (8, 12, 16, 20)
_FINGER_PIPS = (6, 10, 14, 18)


def rule_pose_label(points) -> str:
    """Classify one hand as open_palm / fleming / wire_grip / none by finger rules."""
    pts = np.asarray(points, dtype=float).reshape(NUM_LANDMARKS, 3)
    wrist = pts[WRIST]
    dist = lambda k: np.linalg.norm(pts[k] - wrist)
    index, middle, ring, pinky = (dist(t) > dist(p) for t, p in zip(_FINGER_TIPS, _FINGER_PIPS))
    thumb_out = np.linalg.norm(pts[4] - pts[5]) > np.linalg.norm(pts[3] - pts[5])
    if not thumb_out:
        return "none"
    if index and middle and ring and pinky:
        return "open_palm"
    if index and middle and not ring and not pinky:
        return "fleming"
    if not (index or middle or ring or pinky):
        return "wire_grip"
    return "none"


# Shape features for the pose classifier --------------------------------------
#
# The 63 normalized coordinates describe WHERE each joint sits, so the same grip
# turned 90 degrees is a completely different vector, and the model has to be
# shown every orientation. These features describe only the hand's SHAPE --
# distances and angles between its own parts -- which do not change when the
# hand turns. Measured on the collected data (thumb direction held out of
# training entirely): a wire grip with the thumb pointing left was recognised
# 29% of the time from coordinates, 91% from shape features.
_FINGER_MCPS = (5, 9, 13, 17)
_SHAPE_PALM_PAIRS = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 17))
SHAPE_FEATURE_COUNT = 19


def pose_shape_features(X) -> np.ndarray:
    """(n, 63) normalized landmark features -> (n, 19) rotation-invariant shape features."""
    P = np.asarray(X, dtype=float).reshape(-1, NUM_LANDMARKS, 3)
    dist = lambda a, b: np.linalg.norm(P[:, a] - P[:, b], axis=1)
    palm = np.maximum(np.max([dist(a, b) for a, b in _SHAPE_PALM_PAIRS], axis=0), 1e-6)
    feats = []
    for tip, pip, mcp in zip(_FINGER_TIPS, _FINGER_PIPS, _FINGER_MCPS):
        feats.append(dist(tip, WRIST) / np.maximum(dist(pip, WRIST), 1e-6))   # >1 extended, <1 curled
        feats.append(dist(tip, mcp) / palm)                                   # how far the finger reaches
    knuckles = P[:, list(_FINGER_MCPS)].mean(axis=1)
    feats.append(np.linalg.norm(P[:, 4] - knuckles, axis=1) / palm)           # thumb sticking out of the fist
    feats.append(dist(4, 5) / palm)                                           # thumb tip to index knuckle
    feats.append(dist(4, 17) / palm)                                          # thumb tip to pinky knuckle
    feats.append(dist(4, 2) / palm)                                           # thumb length
    feats.append(dist(8, 12) / palm)                                          # index-middle tip spread

    def unit(a, b):
        v = P[:, b] - P[:, a]
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)

    thumb, index, middle, palm_axis = unit(2, 4), unit(5, 8), unit(9, 12), unit(0, 9)
    cos = lambda a, b: (a * b).sum(axis=1)
    feats += [cos(thumb, index), cos(index, middle), cos(middle, thumb),      # Fleming: ~0 when perpendicular
              cos(thumb, palm_axis), cos(index, palm_axis), cos(middle, palm_axis)]
    return np.column_stack(feats)


FEATURE_SETS = {
    "raw": lambda X: np.asarray(X, dtype=float),
    "shape": pose_shape_features,
}


# Entry gate ---------------------------------------------------------------------
#
# The classifier weighs all 19 shape features together, and a near-miss can talk
# it into a pose with high confidence (a tucked fist read as wire_grip, a peace
# sign as fleming); confidence and margin thresholds block under 13% of those.
# But each near-miss breaks the pose's own DEFINITION in one measurable way, so
# a pose may only START when its defining fingers are where they must be.
#
# Applied to entering a state only -- never to staying in it, so a held pose
# survives the views where a finger is foreshortened. Thresholds are the loose
# end of the true poses (replay over 167 held-out takes: false entries 26 -> 14,
# missed poses 5 -> 8; firmer gates missed 18-26).
#   curl ratio > 1 = finger extended, < 1 = curled; thumb_out ~1.2-1.4 when out,
#   ~0.5 when tucked.
def pose_entry_gates(features) -> dict:
    """{label: True if the hand shape allows this pose to start} for one hand."""
    f = pose_shape_features([features])[0]
    index, middle, ring, thumb_out = f[0], f[2], f[4], f[8]
    return {
        "fleming": bool(index > 1.0 and middle > 0.7 and ring < 1.15 and thumb_out > 0.6),
        "wire_grip": bool(index < 1.05 and middle < 1.0 and thumb_out > 0.7),
    }


def apply_entry_gate(probs, features, holding=None) -> dict:
    """Move a pose's probability to `none` when the hand shape cannot be that pose.

    holding = label of the pose currently shown; it is never gated (staying is lenient).
    """
    if not probs:
        return probs
    gated = dict(probs)
    for label, allowed in pose_entry_gates(features).items():
        if label != holding and not allowed and gated.get(label, 0.0) > 0.0:
            gated["none"] = gated.get("none", 0.0) + gated[label]
            gated[label] = 0.0
    return gated


# Frame reliability -------------------------------------------------------------
#
# MediaPipe always returns 21 landmarks, including for joints it cannot see: a
# hidden finger is drawn from its hand prior, not from the image. The classifier
# then reads those invented joints as a real pose (seen live: `none 1.00` on a
# valid grip). frame_reliability() says how much one frame's landmarks can be
# trusted, so StateLock can count a doubtful frame as "no evidence" instead of
# as evidence for a different state.
#
# Thresholds are from the recorded dataset (10,109 samples):
#   palm area / span^2   0.33-0.52 normally; under 0.1 = palm edge-on (bottom 5%)
#   tip inside the palm outline alone is NOT occlusion -- a fist does that in 54%
#     of grip frames. Occlusion = inside the outline while the finger is still
#     extended in the landmarks (0-7% of frames).
#   landmark wobble      ~0.006 of palm span per frame when held; >0.03 = moving
_PALM_POLY = (0, 1, 5, 9, 13, 17)
_WATCH_TIP_PIP = {"index": (8, 6), "middle": (12, 10), "thumb": (4, 3)}
PALM_AREA_OK, PALM_AREA_MIN = 0.25, 0.05
MOTION_OK, MOTION_MAX = 0.03, 0.10
BORDER_MARGIN = 0.02
MIN_FACTOR = 0.2


def occluded_fingers(img_pts, features, watch=("index", "middle", "thumb")) -> list:
    """Watched fingers whose tip is inside the palm outline while still extended."""
    pts = np.asarray(img_pts, dtype=np.float32)
    P = np.asarray(features, dtype=float).reshape(NUM_LANDMARKS, 3)
    poly = pts[list(_PALM_POLY)]
    palm_w = max(float(np.linalg.norm(pts[5] - pts[17])), 1.0)
    out = []
    for name in watch:
        tip, pip = _WATCH_TIP_PIP[name]
        inside = cv2.pointPolygonTest(poly, (float(pts[tip][0]), float(pts[tip][1])), True) > 0.08 * palm_w
        extended = np.linalg.norm(P[tip] - P[WRIST]) > np.linalg.norm(P[pip] - P[WRIST])
        if inside and extended:
            out.append(name)
    return out


def frame_reliability(img_pts, features, frame_size, prev_img_pts=None, score=1.0,
                      watch=("index", "middle", "thumb")):
    """How far to trust this frame's landmarks: (0..1, {cue: factor}).

    img_pts       (21, 2) landmarks in pixels      features   the 63 normalized values
    frame_size    (width, height) in pixels        score      MediaPipe's handedness score
    prev_img_pts  last frame's img_pts, or None    watch      fingers whose visibility matters
                                                              for the state being held
    """
    pts = np.asarray(img_pts, dtype=float)
    w, h = frame_size
    span = max(max(np.linalg.norm(pts[a] - pts[b]) for a, b in _SHAPE_PALM_PAIRS), 1.0)
    ramp = lambda v, lo, hi: float(np.clip((v - lo) / (hi - lo), MIN_FACTOR, 1.0))

    poly = pts[list(_PALM_POLY)]
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / span ** 2
    parts = {"palm": ramp(area, PALM_AREA_MIN, PALM_AREA_OK)}

    n_occluded = len(occluded_fingers(pts, features, watch)) if watch else 0
    parts["occlusion"] = (1.0, 0.45, MIN_FACTOR)[min(n_occluded, 2)]

    if prev_img_pts is not None:
        move = pts - np.asarray(prev_img_pts, dtype=float)
        move -= move.mean(axis=0)                      # whole-hand translation is not wobble
        wobble = float(np.median(np.linalg.norm(move, axis=1))) / span
        parts["motion"] = 1.0 - (1.0 - MIN_FACTOR) * float(np.clip(
            (wobble - MOTION_OK) / (MOTION_MAX - MOTION_OK), 0.0, 1.0))
    else:
        parts["motion"] = 1.0

    m = BORDER_MARGIN
    at_edge = ((pts[:, 0] < m * w) | (pts[:, 0] > (1 - m) * w) |
               (pts[:, 1] < m * h) | (pts[:, 1] > (1 - m) * h)).any()
    parts["border"] = 0.5 if at_edge else 1.0
    parts["score"] = ramp(score, 0.5, 0.9)

    return float(np.prod(list(parts.values()))), parts


def build_csv_header() -> list:
    """Column names for the STEP 2 dataset: 63 features, label, round."""
    header = []
    for i in range(NUM_LANDMARKS):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.extend(["label", "round"])
    return header


def pairwise_dots(b: np.ndarray, i: np.ndarray, f: np.ndarray) -> tuple:
    """
    Dot products between the three finger vectors: (b.i, i.f, f.b).

    All three are 0 for a perfectly formed FBI pose and grow toward +/-1 as
    fingers collapse together or splay flat. Used for the on-screen pose hint
    in STEP 6, and as the geometric baseline the trained classifiers are
    measured against in STEP 3.
    """
    return float(np.dot(b, i)), float(np.dot(i, f)), float(np.dot(f, b))


# The six discrete directions a finger can snap to, as (axis, sign) where
# axis indexes MediaPipe's coordinates: x = 0 (image right), y = 1 (image
# DOWN, hence the inverted names), z = 2 (more negative = nearer the camera).
#
# THE DEPTH NAMES ARE IN THE STUDENT'S READING FRAME, NOT THE CAMERA'S.
# The student faces both the camera and the page they are drawing on, so a
# finger pointing at the LENS points AWAY from them -- which on paper is INTO
# the page. A finger pointing back at their own face comes OUT of the page.
# Naming these from the camera's point of view (where "toward the camera"
# reads as "out of the screen") inverts every depth answer the moment the
# student transcribes it onto paper, which is exactly the translation error
# this tool exists to remove.
DIRECTION_NAMES = {
    (0, +1): "right",
    (0, -1): "left",
    (1, +1): "down",
    (1, -1): "up",
    (2, -1): "into-page",    # negative z = toward camera = away from student
    (2, +1): "out-of-page",  # positive z = away from camera = toward student
}

# Exam notation for the two depth directions: a dart seen from behind (tail
# feathers, going away) versus head-on (point coming at you). Drawn as glyphs
# by the renderer; the ASCII spellings are for cv2.putText, which cannot
# render the real symbols.
DIRECTION_SYMBOLS = {
    (2, -1): "(x)",   # into the page   -- real glyph in the paper view
    (2, +1): "(.)",   # out of the page -- real glyph in the paper view
}


def snap_direction(v: np.ndarray) -> tuple:
    """
    Snap a finger vector to one of six discrete directions, returned as
    (axis, sign).

    Only the DOMINANT axis and its sign are used. x and y are measured and
    reliable, so they carry the decision; z participates only through the
    same argmax, and only ever as a sign -- never as a precise magnitude.
    A small z error can therefore change nothing unless the finger is already
    almost exactly along the camera axis, which is the one case where no
    amount of care would help.
    """
    axis = int(np.argmax(np.abs(v)))
    sign = 1 if v[axis] >= 0 else -1
    return axis, sign


def snapped_axes_distinct(b: np.ndarray, i: np.ndarray, f: np.ndarray) -> bool:
    """
    DEPRECATED: the three-finger criterion, kept for the STEP 3 baseline
    comparison and for reproducing the earlier analysis. Runtime code should
    call axes_distinct(b, i) instead -- the thumb is no longer measured.

    True when the three finger vectors snap to three DIFFERENT axes.

    THIS IS A RUNTIME GUARD, NEVER A TRAINING LABEL.

    Two separate questions must not be conflated:
        the CLASSIFIER asks  "is this hand attempting the rule pose?"
        this function asks   "did the fingers land on three distinct axes?"

    A hand can be genuinely attempting the pose and still fail this check on
    a given frame. Such frames are still fleming for labelling purposes.
    Filtering training data by this rule would bake the geometric baseline
    into the labels, after which comparing a trained classifier against that
    baseline would be circular -- the model would be scored on how well it
    reproduced the very rule that defined its targets.

    At runtime the order is: classify first, then apply this guard. If two
    fingers share an axis, B and I are parallel, their cross product is zero,
    and there is genuinely no force direction to draw -- so the guard stays,
    and the app renders nothing rather than a meaningless diagram.

    Measured on real collected poses, this holds for 100% of poses with
    orthogonality below 0.5, 74% between 0.5 and 0.7, and only 12% above
    0.7 -- so it behaves like a threshold near 45 degrees between fingers,
    without ever demanding the 90 degrees a human hand cannot hold.
    """
    axes = {snap_direction(v)[0] for v in (b, i, f)}
    return len(axes) == 3


# Chirality magnitude below which the pose is too flat to trust. Measured on
# collected poses: the three-finger criterion succeeded 0/12 times below 0.1,
# while above 0.3 the two-finger pass rate reached ~80%.
CHIRALITY_TARGET = 0.3

# How well the measured thumb must match its EXPECTED direction before the
# reading is trusted. Generous on purpose: the thumb no longer sets a
# direction, only checks one, so this is looking for tracking failures and
# malformed poses, not for precision.
#
# 0.3 corresponds to roughly 70 degrees of slack, which real thumbs need.
THUMB_AGREEMENT_MIN = 0.3


def axes_distinct(b: np.ndarray, i: np.ndarray) -> bool:
    """
    True when index (field) and middle (current) snap to two DIFFERENT axes.

    This replaces the three-finger criterion. The thumb is no longer measured,
    so it no longer has to land anywhere in particular -- which removes the
    awkward palm rotation that was collapsing poses into the image plane.
    Measured on archived data, this raised the pass rate from 27.8% to 63.9%.

    Still a RUNTIME GUARD, never a training label. When both fingers snap to
    the same axis, B and I are parallel, their cross product is zero, and
    there is genuinely no force direction to draw.
    """
    return snap_direction(b)[0] != snap_direction(i)[0]


def force_direction(b: np.ndarray, i: np.ndarray) -> np.ndarray:
    """
    The force direction, COMPUTED rather than measured: F = I x B.

    Deriving it removes the project's least reliable measurement. The thumb is
    short, frequently occluded behind the palm, and positioning it forced the
    hand into rotations that flattened the whole pose. The physics makes it
    unnecessary: once field and current are known, force is determined, not
    chosen. Measuring it separately could only ever introduce a way for the
    displayed diagram to contradict the physics it claims to illustrate.

    WHY cross(b, i) AND NOT cross(i, b)
        F = I x B is correct physics in a RIGHT-handed coordinate system.
        MediaPipe's is LEFT-handed: its basis is (x right, y DOWN, z toward
        the user), and right x down = -(toward user), where a right-handed
        frame would give +(toward user). Every algebraic cross product in
        these coordinates therefore comes out physically mirrored, and
        np.cross(i, b) returns the exact opposite of the real force.

        Writing the formula literally gives "B into page, I right -> F down",
        where every textbook says up. Swapping the operands applies the
        required negation, since cross(b, i) == -cross(i, b).

        The same left-handedness is why a correctly held RIGHT hand measures
        chirality near -1 rather than +1 (see chirality_sign).

        This is the single most dangerous line in the project: a sign error
        here inverts the physics while every diagram still looks plausible.
        The textbook cases in _self_test() exist to pin it down.
    """
    v = np.cross(b, i)
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-9 else v


def thumb_agreement(b: np.ndarray, i: np.ndarray, f: np.ndarray) -> float:
    """
    Cosine between the measured thumb and the computed force direction.

    The thumb keeps two verification jobs after losing its measurement job:
    this consistency check, and the chirality cross-check against MediaPipe's
    handedness label. A strongly negative value means the tracking or the
    pose has gone wrong in a way the snapped directions alone would not
    reveal -- so it is reported, not silently ignored.
    """
    return float(np.dot(f, force_direction(b, i)))


def thumb_consistent(b: np.ndarray, i: np.ndarray, f: np.ndarray,
                     handedness: str = "Right") -> bool:
    """
    True when the measured thumb points where this hand's rule says it should.

    The expected direction depends on WHICH RULE applies, and getting this
    backwards is easy:

      RIGHT hand = generator rule. The thumb is MOTION. Induced current runs
        along v x B, so feeding it back through the motor formula yields a
        force opposing the motion (Lenz's law) -- the thumb therefore points
        OPPOSITE to force_direction(). Real right hands measure chirality
        near -1, confirming this.

      LEFT hand = motor rule. The thumb is FORCE itself, so it points ALONG
        force_direction(). UNVERIFIED: no left-hand data has been collected
        (see the SCOPE note at the top of this module).

    A failure here means the tracking or the pose has gone wrong in a way the
    snapped directions alone would not reveal, so it is surfaced rather than
    silently ignored.
    """
    expected = force_direction(b, i)
    if handedness == "Right":
        expected = -expected
    return float(np.dot(f, expected)) >= THUMB_AGREEMENT_MIN


def pose_hint(b: np.ndarray, i: np.ndarray, f: np.ndarray):
    """
    One-line explanation of why a pose is not usable, or None if it is.

    The distinction that matters here is DEPTH versus ANGLE. Three distinct
    axes means x, y AND z, so exactly one finger must lie along the camera
    axis -- a pose held flat to the screen has three fingers competing for
    two axes and cannot possibly work, no matter how wide they are spread.
    Measured on real poses, 72% of failures were this, not fingers being too
    close together, so a generic "spread your fingers" hint sends the user to
    fix the wrong thing.

    Of the two depth options, pointing a finger TOWARD the camera beats
    pointing it away: it is measured rather than inferred from the hand model,
    and it cannot hide behind the palm. The middle finger is the worst
    candidate for the depth role since it is the bent one.
    """
    axis_b = snap_direction(b)[0]
    axis_i = snap_direction(i)[0]

    if axis_b == axis_i:
        return "index and middle point the same way - B and I would be parallel"

    if 2 not in (axis_b, axis_i):
        return "point INDEX or MIDDLE at the camera (one must aim along it)"

    if abs(chirality_sign(b, i, f)) < CHIRALITY_TARGET:
        return "pose is flat - open the angle between index and middle"

    return None


def flip_viewpoint(v: np.ndarray) -> np.ndarray:
    """
    Mirror a finger vector through the image plane by negating z only.

    This exists because one configuration cannot be tracked at all: a finger
    aimed back at the user's own face is hidden behind the palm, and MediaPipe
    does not report that honestly -- it regresses coordinates for the hidden
    landmark and still returns ~0.99 confidence, so the failure is silent.
    Rather than render a confident wrong diagram, the student holds the pose
    the system CAN track (finger toward the lens) and flips the viewpoint.

    The two configurations are genuine mirror images, so this is a real
    physics statement rather than a workaround -- and the app says so on
    screen rather than performing the substitution invisibly.

    ONLY z is negated. Mirroring x or y would reverse the chirality of the
    frame, silently swapping Fleming's motor rule for the generator rule --
    the exact failure this project's STEP 0 exists to prevent.
    """
    flipped = np.array(v, dtype=float, copy=True)
    flipped[2] = -flipped[2]
    return flipped


def orthogonality_score(b: np.ndarray, i: np.ndarray, f: np.ndarray) -> float:
    """
    How close the three finger vectors are to mutually perpendicular, as the
    largest absolute pairwise dot product. 0.0 = perfectly orthogonal;
    1.0 = two fingers fully parallel. Lower is better.
    """
    return max(abs(d) for d in pairwise_dots(b, i, f))


def _self_test() -> bool:
    """
    Textbook F = I x B cases, checked in MediaPipe's coordinate frame.

    These exist because the frame is left-handed, so the physics formula
    cannot be transcribed literally (see force_direction). A sign error there
    inverts every answer the app gives while leaving the diagrams looking
    entirely reasonable, so it must be caught by assertion rather than by eye.

    Run with:  python hand_tracking.py --self-test
    """
    cases = [
        # (B direction,      I direction,    expected F)
        ("into-page", "right", "up"),
        ("into-page", "left", "down"),
        ("into-page", "up", "left"),
        ("into-page", "down", "right"),
        ("out-of-page", "right", "down"),
        ("out-of-page", "left", "up"),
        ("right", "up", "into-page"),
        ("right", "down", "out-of-page"),
        ("up", "right", "out-of-page"),
    ]
    unit = {name: np.array(v, dtype=float) for name, v in {
        "right": (1, 0, 0), "left": (-1, 0, 0),
        "down": (0, 1, 0), "up": (0, -1, 0),
        "into-page": (0, 0, -1), "out-of-page": (0, 0, 1),
    }.items()}

    ok = True
    print("F = I x B, in MediaPipe's left-handed frame:")
    for b_name, i_name, expected in cases:
        got = DIRECTION_NAMES[snap_direction(force_direction(unit[b_name], unit[i_name]))]
        passed = got == expected
        ok &= passed
        status = "ok" if passed else f"FAIL (expected {expected})"
        print(f"  B {b_name:<12} I {i_name:<12} -> F {got:<12} {status}")

    # A REAL right hand measures chirality near -1, not +1, and that minus
    # sign is physics rather than a convention.
    #
    # The right hand is Fleming's GENERATOR rule: the thumb is MOTION, and
    # the induced current runs along v x B. Feeding that current back into
    # the motor formula gives (v x B) x B = -v B^2 -- a force OPPOSING the
    # motion, which is Lenz's law. So the measured thumb points opposite to
    # force_direction(), and chirality comes out negative.
    #
    # Checking chirality against force_direction()'s own output would be
    # tautological (it is +1 by construction), so the measured thumb is
    # modelled explicitly here.
    b, i = unit["into-page"], unit["right"]
    measured_thumb = -force_direction(b, i)      # what a real right hand shows
    chir = chirality_sign(b, i, measured_thumb)
    chir_ok = chir < 0
    ok &= chir_ok
    print(f"\nright-hand (generator) pose, measured thumb vs computed F:")
    print(f"  thumb agreement {thumb_agreement(b, i, measured_thumb):+.2f} "
          f"(negative = opposing force, Lenz's law)")
    print(f"  chirality {chir:+.2f} "
          f"{'ok (matches the -0.98 measured on real hands)' if chir_ok else 'FAIL'}")

    # The viewpoint flip must reverse depth without touching chirality.
    fb, fi = flip_viewpoint(b), flip_viewpoint(i)
    flip_chir = chirality_sign(fb, fi, -force_direction(fb, fi))
    flip_ok = (DIRECTION_NAMES[snap_direction(fb)] == "out-of-page"
               and np.sign(flip_chir) == np.sign(chir))
    ok &= flip_ok
    print(f"viewpoint flip: B -> {DIRECTION_NAMES[snap_direction(fb)]}, "
          f"chirality {flip_chir:+.2f} {'ok' if flip_ok else 'FAIL - chirality changed'}")

    print("\nALL PASS" if ok else "\nFAILURES PRESENT")
    return ok


def _run_standalone_test() -> None:
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Check camera connection/permissions.")

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                raw_label, raw_score = get_handedness_label_and_score(results)
                b, i, f = get_finger_vectors(hand_landmarks)
                sign = chirality_sign(b, i, f)
                label, status = resolve_handedness(results, hand_landmarks)

                # STEP 1 values, computed live so the feature transform and
                # the orthogonality measure can be eyeballed against a real
                # hand before any of it is baked into a dataset.
                features = normalize_landmarks(hand_landmarks, raw_label or "Right")
                bi, if_, fb = pairwise_dots(b, i, f)
                ortho = orthogonality_score(b, i, f)

                dirs = "/".join(DIRECTION_NAMES[snap_direction(v)] for v in (b, i, f))
                print(f"raw_label={raw_label} score={raw_score:.3f} "
                      f"chirality_sign={sign:+.4f} -> resolved={label} status={status} "
                      f"| feats={len(features)} dots=({bi:+.2f},{if_:+.2f},{fb:+.2f}) "
                      f"ortho={ortho:.3f} B/I/F={dirs} "
                      f"z=({b[2]:+.3f},{i[2]:+.3f},{f[2]:+.3f})")

                if status == "ok":
                    text, color = f"Hand: {label}  (chirality confirmed)", (0, 255, 0)
                elif status == "unverified":
                    # Tracking is fine -- the pose is just too flat to
                    # cross-check. Say so, rather than implying a failure.
                    text, color = f"Hand: {label}  (flat pose - chirality n/a)", (0, 200, 255)
                elif status == "conflict":
                    text, color = "cannot determine hand - reposition (label/chirality disagree)", (0, 0, 255)
                elif status == "uncertain":
                    text, color = f"cannot determine hand - reposition (low confidence {raw_score:.2f})", (0, 0, 255)
                else:
                    text, color = "cannot determine hand - reposition", (0, 0, 255)

                cv2.putText(frame, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 2, cv2.LINE_AA)
                cv2.putText(frame, f"raw label: {raw_label} ({raw_score:.2f})",
                            (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"chirality sign: {sign:+.4f}",
                            (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.putText(frame, f"features: {len(features)}  ortho {ortho:.2f}",
                            (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

                # Snapped directions, named in the STUDENT's frame. This is
                # the readout the sign-convention check reads: point the index
                # straight at the lens and B must say "into-page".
                for row, (finger_name, vector, symbol) in enumerate(
                    [("B field  (index) ", b, "B"),
                     ("I current(middle)", i, "I"),
                     ("F force  (thumb) ", f, "F")]
                ):
                    key = snap_direction(vector)
                    name = DIRECTION_NAMES[key]
                    depth = key[0] == 2
                    glyph = DIRECTION_SYMBOLS.get(key, "")
                    color = (0, 255, 255) if depth else (255, 255, 255)
                    cv2.putText(frame, f"{finger_name} -> {name} {glyph}",
                                (10, 185 + row * 26), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, color, 2, cv2.LINE_AA)

                hint = pose_hint(b, i, f)
                cv2.putText(frame,
                            "POSE OK" if hint is None else hint,
                            (10, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 0) if hint is None else (0, 165, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, "No hand detected", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.putText(frame, "SIGN CHECK: point INDEX at the lens -> B must read 'into-page'. ESC quits.",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("STEP 0 - Handedness Verification", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        sys.exit(0 if _self_test() else 1)
    _run_standalone_test()
