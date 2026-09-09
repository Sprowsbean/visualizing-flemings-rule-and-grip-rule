"""
Step 4: Real-time gesture recognition.

Loads the SVM trained in Step 3 and classifies the live MediaPipe hand
landmarks every frame as "gun_pose" or "thumb_down". Uses the exact
same normalize_landmarks() transform as data collection (Step 2) so
there is no train/inference feature mismatch.

Run directly for a standalone visual test:
    python gesture_classifier.py
Or import predict_gesture() into game.py for Step 5+.
"""

import warnings

import joblib
import cv2
import mediapipe as mp

from landmark_utils import normalize_landmarks

# Silence a known noisy protobuf deprecation warning that MediaPipe
# triggers internally on every frame; harmless, just log spam.
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

MODEL_PATH = "gesture_model.pkl"

# Below this confidence, treat the reading as ambiguous and report no
# gesture rather than forcing a guess -- avoids jittery/false triggers
# on borderline hand poses (mid-transition between gestures, etc).
CONFIDENCE_THRESHOLD = 0.7

_model = joblib.load(MODEL_PATH)


def predict_gesture(hand_landmarks):
    """
    Classify a single hand's landmarks.

    Returns (label: str, confidence: float) if confidence is above
    CONFIDENCE_THRESHOLD, otherwise (None, confidence).
    """
    features = normalize_landmarks(hand_landmarks)
    probabilities = _model.predict_proba([features])[0]
    best_index = probabilities.argmax()
    label = _model.classes_[best_index]
    confidence = probabilities[best_index]

    if confidence < CONFIDENCE_THRESHOLD:
        return None, confidence
    return label, confidence


def _run_standalone_test() -> None:
    """Visual smoke test: webcam + live predicted label overlay."""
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

                label, confidence = predict_gesture(hand_landmarks)
                if label is not None:
                    text = f"{label} ({confidence:.2f})"
                    color = (0, 255, 0) if label == "gun_pose" else (0, 165, 255)
                else:
                    text = f"uncertain ({confidence:.2f})"
                    color = (0, 0, 255)

                cv2.putText(frame, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, color, 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, "No hand detected", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.putText(frame, "Press ESC to quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Real-Time Gesture Recognition - Step 4", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _run_standalone_test()
