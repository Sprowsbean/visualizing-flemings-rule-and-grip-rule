"""
Step 1: Basic MediaPipe hand tracking test.

Confirms the webcam feed works, MediaPipe Hands detects a single hand,
draws all 21 landmarks + connections, and shows the detected handedness
(Left/Right) with its confidence score.

This is a standalone smoke test only -- no gesture classification or
game logic lives here. Run it directly: `python hand_tracking.py`
"""

import warnings

import cv2
import mediapipe as mp

# Silence a known noisy protobuf deprecation warning that MediaPipe
# triggers internally on every frame; harmless, just log spam.
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

# MediaPipe helpers: `hands` is the landmark detector, `drawing_utils`
# draws the 21-point skeleton, `drawing_styles` gives it sensible default colors.
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Check camera connection/permissions.")

    # Single hand only, per the project's interaction model.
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

            # Mirror the frame so movement matches the user's expectation
            # (moving right on screen when their hand moves right).
            frame = cv2.flip(frame, 1)

            # MediaPipe expects RGB; OpenCV captures in BGR.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    # handedness.classification[0] holds the top label + score
                    # for this detected hand (MediaPipe reports as seen by the
                    # camera, i.e. already mirror-corrected relative to the user).
                    label = handedness.classification[0].label
                    score = handedness.classification[0].score

                    # Anchor the text near the wrist landmark (landmark 0).
                    h, w, _ = frame.shape
                    wrist = hand_landmarks.landmark[0]
                    text_x, text_y = int(wrist.x * w), int(wrist.y * h) - 20

                    cv2.putText(
                        frame,
                        f"{label} ({score:.2f})",
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

            cv2.putText(
                frame,
                "Press ESC to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Hand Tracking Test - Step 1", frame)

            # ESC key = instant quit fallback, checked every frame.
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
