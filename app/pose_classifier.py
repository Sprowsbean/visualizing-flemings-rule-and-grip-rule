"""
STEP 4: Real-time pose recognition for the hand viewer.

Loads the model trained in STEP 3 (pose_model.pkl) and classifies live
MediaPipe hand landmarks as open_palm / fleming / wire_grip / none, using the
exact same normalize_landmarks() transform as collection (collect_poses.py).

The classifier only decides WHICH viewer state to show. Everything that moves
-- finger directions, rotation angles, the wire -- still comes from the finger
geometry in rotate.py.

A missing model is not fatal at import: rotate.py
must still start (in idle, with the 0/1/2 debug keys) before a model exists.

Run directly for a standalone live test:
    python app/pose_classifier.py
Keys: t = switch hold/toggle trigger mode, ESC = quit.
"""

import os
import time
import warnings

import joblib

from hand_tracking import FEATURE_SETS, normalize_landmarks

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pose_model.pkl")

# Below this the top label is reported as uncertain (None). StateLock works on
# the full probability dict instead, with its own enter/stay thresholds.
CONFIDENCE_THRESHOLD = 0.6


class PoseClassifier:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.model = joblib.load(model_path) if os.path.isfile(model_path) else None
        # Which features the model was trained on (set by train_classifier.py); older models: raw
        self.feature_set = getattr(self.model, "feature_set", "raw")
        self._transform = FEATURE_SETS[self.feature_set]

    @property
    def ready(self) -> bool:
        return self.model is not None

    def probabilities(self, hand_landmarks, handedness: str = "Right"):
        """{label: probability} for one hand, or None when no model is loaded."""
        if self.model is None:
            return None
        features = self._transform([normalize_landmarks(hand_landmarks, handedness)])
        probs = self.model.predict_proba(features)[0]
        return {label: float(p) for label, p in zip(self.model.classes_, probs)}

    def predict(self, hand_landmarks, handedness: str = "Right"):
        """(label, confidence); label is None below CONFIDENCE_THRESHOLD or without a model."""
        probs = self.probabilities(hand_landmarks, handedness)
        if not probs:
            return None, 0.0
        label = max(probs, key=probs.get)
        if probs[label] < CONFIDENCE_THRESHOLD:
            return None, probs[label]
        return label, probs[label]


LABEL_COLORS = {
    "open_palm": (255, 200, 0),
    "fleming": (0, 255, 0),
    "wire_grip": (255, 120, 0),
    "none": (180, 180, 180),
}


def _run_standalone_test() -> None:
    """Live test: raw label, per-class probability bars, and the locked state."""
    import cv2
    import mediapipe as mp

    import numpy as np

    from state_lock import STATE_LABEL, STATE_NAMES, StateLock
    from hand_tracking import apply_entry_gate, frame_reliability, get_handedness_label_and_score

    classifier = PoseClassifier()
    if not classifier.ready:
        raise SystemExit(f"{MODEL_PATH} not found. Collect with training/collect_poses.py, then run\n"
                         f"python training/train_classifier.py")

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    lock = StateLock("hold")
    prev_pts = None
    watch = {0: (), 1: ("index", "middle", "thumb"), 2: ("thumb",)}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Check camera connection/permissions.")

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                        min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            probs, note, trust, pts = None, "No hand detected", 1.0, None
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                handedness, score = get_handedness_label_and_score(results)
                if handedness == "Left":
                    note = "Left hand - this model is right-hand only"
                else:
                    # Same chain as rotate.py: classify, entry gate, reliability
                    fh, fw = frame.shape[:2]
                    features = normalize_landmarks(hand, "Right")
                    pts = np.array([[lm.x * fw, lm.y * fh] for lm in hand.landmark])
                    probs = apply_entry_gate(classifier.probabilities(hand, "Right"), features,
                                             holding=STATE_LABEL.get(lock.state))
                    trust, _ = frame_reliability(pts, features, (fw, fh), prev_pts, score or 1.0,
                                                 watch[lock.state])
                    note = None
            prev_pts = pts

            state = lock.update(probs, time.perf_counter(), trust)

            if probs:
                label = max(probs, key=probs.get)
                cv2.putText(frame, f"raw: {label} ({probs[label]:.2f})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, LABEL_COLORS.get(label, (255, 255, 255)), 2)
                for i, (lab, p) in enumerate(sorted(probs.items())):
                    y = 60 + i * 24
                    cv2.rectangle(frame, (130, y - 14), (130 + int(200 * p), y), LABEL_COLORS.get(lab), -1)
                    cv2.putText(frame, lab, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            elif note:
                cv2.putText(frame, note, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            h = frame.shape[0]
            cv2.putText(frame, f"state: {state} {STATE_NAMES[state]}   mode: {lock.mode} (t)",
                        (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if lock.candidate is not None and lock.progress > 0:
                cv2.rectangle(frame, (10, h - 35), (10 + int(200 * lock.progress), h - 25), (0, 255, 255), -1)
                cv2.putText(frame, f"-> {STATE_NAMES[lock.candidate]}", (220, h - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, f"trust {trust:.2f}{' FROZEN' if lock.frozen else ''}   fade {lock.fade:.2f}   "
                               f"changes {lock.changes}   ESC quit",
                        (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("STEP 4 - Pose Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord("t"):
                lock.toggle_mode()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _run_standalone_test()
