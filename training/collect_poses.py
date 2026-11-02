"""
STEP 2: Pose-validity data collection.

Captures live MediaPipe hand landmarks, lets you label the current pose with
a keypress, and appends the 63-feature vector (from hand_tracking.py, the
same transform used at inference time) plus its label and round number to a
CSV dataset for STEP 3.

FOUR CLASSES (right hand only -- left-hand frames are not saved)
    open_palm   all five fingers out                          -> viewer state 0
    fleming     the hand is genuinely ATTEMPTING the rule pose: thumb, index
                and middle out, ring and pinky curled         -> viewer state 1
    wire_grip   fist with the thumb out, as if gripping a wire -> viewer state 2
    none        everything else, dominated by near-misses

VARIATIONS
    Each class has its own list of variations (VARIATION_PROMPTS below).
    Press `h` to cycle them for the class you are recording. Cover every
    variation in every round; that spread is what lets the model recognise
    the pose at the angles the viewer is actually used at.

LABEL BY INTENT, NOT BY THE AXIS CHECK
    A frame is fleming whenever the hand is attempting the pose, whether
    or not the three fingers happen to snap to three distinct axes on that
    frame. The axis check is a RUNTIME guard applied after classification,
    never a labelling criterion.

    This matters for more than tidiness. Labelling by the axis check would
    make the trained classifier's targets a restatement of the geometric
    baseline, and STEP 3's comparison between the two would be circular --
    the model would be graded on reproducing the rule that defined its own
    labels. Keeping the labels independent is what makes that comparison
    mean anything.

    Collect the full range: index toward camera, index toward yourself,
    index sideways left and right, thumb up AND thumb down, and the same
    with middle and thumb taking the camera axis. Thumb-down is a physically
    valid configuration; collecting only thumb-up teaches the classifier
    that "valid" means "thumb up".

WHY THE `none` CLASS DECIDES WHETHER THIS PROJECT WORKS
    A `none` class made only of fists is trivially separable, and will report
    something like 99% accuracy that means nothing -- the app will then
    happily show a confident diagram for a half-formed pose. The class must
    be dominated by NEAR-MISSES: two fingers extended with the third curled,
    all three extended but splayed flat instead of orthogonal, the thumb only
    partly out, and mid-transition frames. The on-screen prompt cycles
    through these so the variety actually gets collected.

ROUNDS
    A "round" is one uninterrupted stretch of collecting at a given position,
    distance and hand angle. Consecutive video frames of a held pose are
    near-duplicates; recording the round lets STEP 3 split train from test BY
    ROUND, so those duplicates cannot straddle the split and inflate the
    score. Each run starts a new round; press `n` after you move, change
    distance (aim for 40-70cm) or change angle.

EXTRA DIAGNOSTIC COLUMNS
    Beyond the 63 features, each row also stores handedness, the three
    pairwise finger dot products and the chirality sign. These are NOT
    classifier features -- STEP 3 excludes them from X. They exist so the
    geometric baseline (a threshold on the dot products) can be fitted and
    measured on exactly the same rows as the trained models.

HOW COLLECTION WORKS
    Recording is a TOGGLE, not a tap-per-sample. Press a label key once and
    the script counts down, then records continuously at CAPTURE_HZ while you
    hold the pose; press it again (or SPACE) to stop. Tapping a key hundreds
    of times both invites RSI and produces worse data, because the hand jerks
    on every press.

    The countdown exists so the samples captured are of the POSE, not of the
    hand travelling back from the keyboard.

Controls
    p   start/stop recording "open_palm"
    f   start/stop recording "fleming"
    g   start/stop recording "wire_grip"
    x   start/stop recording "none"           (near-misses, see above)
    SPACE  stop recording
    n   start a new round (after moving / changing distance or angle)
    h   cycle the variation prompt for the selected class
    q   quit and finish (ESC also works)

    NOTE: keypresses only reach the app while the VIDEO WINDOW has focus --
    click it once before pressing anything. The counters are the proof a key
    registered.

Run: python training/collect_poses.py
"""

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))   # hand_tracking.py: the same features the app uses
import time
import warnings

import cv2
import mediapipe as mp

from hand_tracking import (
    POSE_LABELS,
    build_csv_header,
    chirality_sign,
    get_finger_vectors,
    get_handedness_label_and_score,
    normalize_landmarks,
    orthogonality_score,
    pairwise_dots,
    pose_hint,
    snap_direction,
    snapped_axes_distinct,
    DIRECTION_NAMES,
)

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

CSV_PATH = os.path.join(ROOT, "training", "data", "pose_data.csv")

# Diagnostic columns appended after the standard [63 features, label, round].
DIAGNOSTIC_COLUMNS = ["handedness", "dot_bi", "dot_if", "dot_fb", "chirality"]

POSE_KEYS = {
    ord("p"): "open_palm",
    ord("f"): "fleming",
    ord("g"): "wire_grip",
    ord("x"): "none",
}

# Rough per-class goals, shown as on-screen progress. These are GUIDES, never
# gates: collection happens across several rounds, so a cumulative cap that
# halted recording would make it impossible to add the later rounds that the
# STEP 3 train/test split depends on.
#
# `none` is set higher because it is by far the broadest class -- it has to
# cover every near-miss, while each real class is essentially one pose seen from
# different angles. A larger share for the catch-all is appropriate here:
# wrongly accepting a malformed pose (and drawing a confident wrong diagram)
# is a worse failure than wrongly rejecting a good one.
TARGET_PER_CLASS = {
    "open_palm": 200,
    "fleming": 300,      # most orientations to cover: it is the pose users rotate
    "wire_grip": 250,
    "none": 400,
}

# Each take is bounded so recording stops on its own rather than running until
# you remember to press a key. Six seconds at CAPTURE_HZ; repeat takes freely
# across rounds to build the totals above.
SAMPLES_PER_TAKE = 60

# Samples per second while recording. Deliberately below the ~30fps camera
# rate: consecutive frames of a held pose are near-identical, so saving every
# frame inflates the row count without adding information. ~10Hz fills a
# class in about 18 seconds of holding.
CAPTURE_HZ = 10.0

# Countdown before recording starts, so the first samples are of the pose
# rather than of the hand returning from the keyboard.
PREP_SECONDS = 2.0

LABEL_COLORS = {
    "open_palm": (255, 200, 0),
    "fleming": (0, 255, 0),
    "wire_grip": (255, 120, 0),
    "none": (200, 200, 200),
}

# Per-class variations, cycled on screen with `h`. Cover all of them in every
# round. `none` must be dominated by NEAR-MISSES, especially the ones closest
# to a real class (thumb-tucked fist vs wire_grip, two-finger poses vs
# fleming), or the model learns that anything vaguely similar is a real pose.
VARIATION_PROMPTS = {
    "open_palm": [
        "palm: facing camera, fingers spread",
        "palm: facing camera, fingers together",
        "palm: BACK of hand to camera",
        "palm: fingers pointing sideways / down",
        "palm: tilted ~45 deg, relaxed slight curl",
    ],
    "fleming": [
        "fleming: index AT camera, thumb up",
        "fleming: index up, thumb toward you",
        "fleming: index left / right, thumb up",
        "fleming: THUMB DOWN (still valid)",
        "fleming: middle finger at camera",
        "fleming: thumb at camera",
        "fleming: loose ~70 deg, not perfect 90",
        "fleming: SLOWLY ROTATE while recording",
    ],
    "wire_grip": [
        "wire: thumb UP",
        "wire: thumb DOWN",
        "wire: thumb LEFT / RIGHT",
        "wire: thumb toward camera",
        "wire: knuckles to camera / palm side to camera",
        "wire: holding a real pen as the wire",
        "wire: tight fist vs loose grip",
        "wire: SLOWLY ROTATE while recording",
    ],
    "none": [
        "none: fist, THUMB TUCKED in",
        "none: thumb only PARTLY out",
        "none: index+middle out, thumb curled (peace)",
        "none: index+thumb out only (L / gun)",
        "none: pointing, single finger",
        "none: half-open relaxed hand",
        "none: OK sign / pinch / rock sign",
        "none: mid-transition (move between poses)",
    ],
}


def _expected_header() -> list:
    return build_csv_header() + DIAGNOSTIC_COLUMNS


def _verify_existing_csv() -> None:
    """
    Refuse to append to a CSV whose columns don't match what we write now.
    Silently mixing two schemas would produce a dataset that trains without
    error but is quietly corrupt, which is far worse than stopping here.
    """
    if not os.path.isfile(CSV_PATH):
        return

    with open(CSV_PATH, newline="") as f:
        header = next(csv.reader(f), [])

    if header != _expected_header():
        sys.exit(
            f"{CSV_PATH} already exists but its columns do not match the current\n"
            f"format ({len(header)} columns found, {len(_expected_header())} expected).\n"
            f"Move or delete it before collecting, so the two schemas don't mix."
        )


def _load_existing_state():
    """Return (per-label counts so far, next unused round number)."""
    counts = {label: 0 for label in POSE_LABELS}
    max_round = -1

    if os.path.isfile(CSV_PATH):
        with open(CSV_PATH, newline="") as f:
            for row in csv.DictReader(f):
                if row["label"] in counts:
                    counts[row["label"]] += 1
                try:
                    max_round = max(max_round, int(row["round"]))
                except (KeyError, TypeError, ValueError):
                    pass  # malformed row; don't let it break the counter

    return counts, max_round + 1


def main() -> None:
    _verify_existing_csv()

    file_exists = os.path.isfile(CSV_PATH)
    counts, current_round = _load_existing_state()

    csv_file = open(CSV_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(_expected_header())

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Check camera connection/permissions.")

    samples_this_round = 0
    prompt_label = "fleming"   # class whose variations `h` cycles
    prompt_index = {label: 0 for label in VARIATION_PROMPTS}

    # Recording state machine:
    #   recording_label is None      -> idle
    #   now < record_start_time      -> counting down (nothing saved yet)
    #   otherwise                    -> saving at CAPTURE_HZ
    recording_label = None
    record_start_time = 0.0
    next_capture_time = 0.0
    take_count = 0  # samples saved in the current take, capped at SAMPLES_PER_TAKE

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

            row_prefix = None  # features for the current frame, or None
            diagnostics = None
            ortho = None
            handedness = None

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                handedness, _score = get_handedness_label_and_score(results)
                handedness = handedness or "Right"
                row_prefix = normalize_landmarks(hand_landmarks, handedness)

                b, i, f = get_finger_vectors(hand_landmarks)
                bi, if_, fb = pairwise_dots(b, i, f)
                ortho = orthogonality_score(b, i, f)
                snaps_ok = snapped_axes_distinct(b, i, f)
                snap_text = " / ".join(
                    DIRECTION_NAMES[snap_direction(v)] for v in (b, i, f)
                )
                diagnostics = [handedness, f"{bi:.6f}", f"{if_:.6f}",
                               f"{fb:.6f}", f"{chirality_sign(b, i, f):.6f}"]

            # --- capture, while recording and past the countdown ---------
            now = time.time()
            if recording_label is not None and now >= record_start_time:
                if row_prefix is not None and handedness == "Left":
                    pass  # right-hand dataset: never save a left hand
                elif row_prefix is None:
                    # Hand left the frame mid-take. Skip silently rather than
                    # saving nothing-shaped rows; recording stays armed so it
                    # resumes as soon as the hand is back.
                    pass
                elif now >= next_capture_time:
                    writer.writerow(row_prefix + [recording_label, current_round] + diagnostics)
                    csv_file.flush()
                    counts[recording_label] += 1
                    samples_this_round += 1
                    take_count += 1
                    next_capture_time = now + 1.0 / CAPTURE_HZ

                    # Bound the TAKE, not the cumulative total -- see the
                    # SAMPLES_PER_TAKE comment. Capping cumulatively would
                    # block the later rounds STEP 3's split depends on.
                    if take_count >= SAMPLES_PER_TAKE:
                        recording_label = None

            # --- on-screen guidance -------------------------------------
            cv2.putText(frame, "p=open_palm  f=fleming  g=wire_grip  x=none",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "SPACE=stop  n=new round  h=next variation  q/ESC=quit",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            for idx, label in enumerate(POSE_LABELS):
                target = TARGET_PER_CLASS[label]
                mark = " OK" if counts[label] >= target else ""
                cv2.putText(frame, f"{label}: {counts[label]}/{target}{mark}",
                            (10, 85 + idx * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            LABEL_COLORS[label], 2, cv2.LINE_AA)

            y = 85 + len(POSE_LABELS) * 26
            cv2.putText(frame, f"round {current_round} ({samples_this_round} samples)",
                        (10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            variations = VARIATION_PROMPTS[prompt_label]
            cv2.putText(frame, f"[{prompt_index[prompt_label] + 1}/{len(variations)}] "
                        f"{variations[prompt_index[prompt_label]]}",
                        (10, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

            if row_prefix is not None and handedness == "Left":
                cv2.putText(frame, "LEFT hand - not saved (right-hand dataset)", (10, 430),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
            elif row_prefix is None:
                cv2.putText(frame, "No hand detected - nothing will be saved", (10, 430),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
            else:
                # Live pose readout. The BINARY verdict leads, not the angle:
                # what matters is whether the three fingers land on three
                # different axes, which is the actual physical requirement.
                # Chasing a low orthogonality number asks for a precision the
                # hand cannot hold and the renderer does not need.
                #
                # Shown but deliberately NOT enforced -- auto-rejecting samples
                # would bake the geometric baseline's own rule into the
                # training data, and STEP 3 could no longer fairly compare the
                # trained models against it.
                # LABELLING RULE, kept prominent because the temptation to
                # label by the axis check is exactly the bias to avoid.
                cv2.putText(frame, "label fleming whenever ATTEMPTING the rule pose",
                            (10, 404), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

                # Everything below is NEUTRAL DIAGNOSTIC TEXT, deliberately
                # not colour-coded pass/fail. The axis check is a runtime
                # guard, not a labelling criterion: a green "POSE OK" here
                # would read as "record now" and would filter the training
                # set by the geometric rule through the UI, making the later
                # baseline comparison circular.
                axis_note = "3 distinct" if snaps_ok else "collision (runtime guard would block)"
                cv2.putText(frame, f"B/I/F -> {snap_text}", (10, 428),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.putText(frame, f"axis check: {axis_note}   [diagnostic only]", (10, 448),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.putText(frame, f"hand: {handedness}   ortho: {ortho:.2f}", (10, 468),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.putText(frame, "Move / change distance (40-70cm) / change angle, then press n",
                        (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

            # --- recording banner ---------------------------------------
            # Deliberately large and centred: an empty dataset at the end of
            # a session is a miserable way to discover the keys weren't
            # registering, so the recording state has to be unmissable.
            if recording_label is not None:
                remaining = record_start_time - now
                height, width = frame.shape[:2]
                if remaining > 0:
                    banner = f"GET READY: {recording_label}   {remaining:.1f}"
                    banner_color = (0, 200, 255)
                else:
                    banner = (f"REC {recording_label}  take {take_count}/{SAMPLES_PER_TAKE}"
                              f"   (total {counts[recording_label]}/{TARGET_PER_CLASS[recording_label]})")
                    banner_color = (0, 0, 255)
                    # Blinking dot, so a frozen frame is distinguishable from
                    # an actively recording one.
                    if int(now * 2) % 2 == 0:
                        cv2.circle(frame, (width - 40, 40), 14, (0, 0, 255), -1)

                cv2.rectangle(frame, (0, height // 2 - 34), (width, height // 2 + 14),
                              (0, 0, 0), -1)
                cv2.putText(frame, banner, (20, height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, banner_color, 2, cv2.LINE_AA)

            cv2.imshow("STEP 2 - Pose Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            if key == ord("h"):
                prompt_index[prompt_label] = (prompt_index[prompt_label] + 1) % len(
                    VARIATION_PROMPTS[prompt_label])
                continue
            if key == ord(" "):
                recording_label = None
                continue
            if key == ord("n"):
                # Changing position mid-take would put two different setups in
                # one round, which is exactly what rounds exist to prevent.
                recording_label = None
                # Only advance if this round has data, so mashing `n` doesn't
                # create a run of empty round numbers.
                if samples_this_round > 0:
                    current_round += 1
                    samples_this_round = 0
                continue
            if key in POSE_KEYS:
                label = POSE_KEYS[key]
                prompt_label = label           # show this class's variations
                if recording_label == label:
                    recording_label = None          # same key again -> stop
                else:
                    recording_label = label
                    record_start_time = time.time() + PREP_SECONDS
                    next_capture_time = record_start_time
                    take_count = 0

    cap.release()
    cv2.destroyAllWindows()
    csv_file.close()

    total = sum(counts.values())
    print("Saved samples ->")
    for label in POSE_LABELS:
        print(f"  {label}: {counts[label]}")
    print(f"Total: {total} samples across {current_round + 1} round(s)")
    print(f"Dataset written to {os.path.abspath(CSV_PATH)}")

    # Say plainly whether this dataset can actually be trained on. Finding
    # out at training time is a slower and more confusing way to learn it.
    problems = []
    if total == 0:
        problems.append(
            "No samples were saved. Keypresses only reach the app while the VIDEO\n"
            "  WINDOW has focus -- click it once, then press p / f / g / x and watch the\n"
            "  counters move."
        )
    if current_round < 1:
        problems.append(
            "Only one round. STEP 3 needs at least two to hold one out for testing,\n"
            "  so any accuracy it reported would be meaningless. Press `n` after\n"
            "  moving / changing distance or angle, then collect again."
        )
    for label in POSE_LABELS:
        if 0 < counts[label] < TARGET_PER_CLASS[label] // 2:
            problems.append(
                f"Class '{label}' has {counts[label]} samples; aim for ~{TARGET_PER_CLASS[label]}."
            )

    if problems:
        print("\nBefore training, note:")
        for problem in problems:
            print(f"- {problem}")
    else:
        print("\nDataset looks usable. Next: python training/train_classifier.py")


if __name__ == "__main__":
    main()
