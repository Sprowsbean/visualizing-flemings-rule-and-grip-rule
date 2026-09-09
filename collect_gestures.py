"""
Step 2: Gesture data collection script.

Captures live MediaPipe hand landmarks, lets the user label the current
pose with a keypress, and appends the 63-feature vector (21 landmarks x
x,y,z) to a CSV dataset used later to train the gesture classifier.

Controls:
    g   - save current landmarks as "gun_pose"
    t   - save current landmarks as "thumb_down"
    q   - quit and finish (ESC also works)

Run: python collect_gestures.py
"""

import csv
import os
import warnings

import cv2
import mediapipe as mp

from landmark_utils import build_csv_header, normalize_landmarks

# Silence a known noisy protobuf deprecation warning that MediaPipe
# triggers internally on every frame; harmless, just log spam.
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

CSV_PATH = "gesture_data.csv"
GESTURE_KEYS = {
    ord("g"): "gun_pose",
    ord("t"): "thumb_down",
}


def main() -> None:
    file_exists = os.path.isfile(CSV_PATH)
    csv_file = open(CSV_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(build_csv_header())

    # Track how many samples of each class have been saved this session
    # (plus whatever already existed in the CSV) so the on-screen counter
    # reflects real progress toward the ~150-200 per class target.
    counts = {"gun_pose": 0, "thumb_down": 0}
    if file_exists:
        with open(CSV_PATH, newline="") as f:
            for row in csv.DictReader(f):
                if row["label"] in counts:
                    counts[row["label"]] += 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Check camera connection/permissions.")

    current_features = None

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

            current_features = None
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
                current_features = normalize_landmarks(hand_landmarks)

            # On-screen instructions and live sample counters.
            cv2.putText(frame, "g=gun_pose  t=thumb_down  q/ESC=quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Vary angle/distance/position between samples!",
                        (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"gun_pose: {counts['gun_pose']}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"thumb_down: {counts['thumb_down']}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
            if current_features is None:
                cv2.putText(frame, "No hand detected", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow("Gesture Data Collection - Step 2", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            if key in GESTURE_KEYS and current_features is not None:
                label = GESTURE_KEYS[key]
                writer.writerow(current_features + [label])
                csv_file.flush()
                counts[label] += 1

    cap.release()
    cv2.destroyAllWindows()
    csv_file.close()
    print(f"Saved samples -> gun_pose: {counts['gun_pose']}, thumb_down: {counts['thumb_down']}")
    print(f"Dataset written to {os.path.abspath(CSV_PATH)}")


if __name__ == "__main__":
    main()
