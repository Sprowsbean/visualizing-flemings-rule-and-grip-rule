"""
Shared landmark feature extraction.

Used by BOTH collect_gestures.py (data collection) and the real-time
gesture classifier (Step 4) so the exact same transform is applied at
training time and inference time -- any drift between the two would
silently break the classifier.
"""

WRIST = 0
MIDDLE_FINGER_MCP = 9
NUM_LANDMARKS = 21


def normalize_landmarks(hand_landmarks) -> list:
    """
    Convert MediaPipe's 21 landmarks into a flat 63-value feature vector
    that is both translation- and scale-invariant:

    1. Translation-invariant: subtract the wrist (landmark 0) position
       from every landmark, so the feature vector describes hand SHAPE
       rather than where the hand sits in the camera frame.
    2. Scale-invariant: divide by the wrist-to-middle-MCP (landmark 9)
       distance, so the same gesture is recognized whether the hand is
       close to or far from the camera.
    """
    landmarks = hand_landmarks.landmark
    wrist = landmarks[WRIST]

    rel = [(lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z) for lm in landmarks]

    hand_size = (rel[MIDDLE_FINGER_MCP][0] ** 2 + rel[MIDDLE_FINGER_MCP][1] ** 2) ** 0.5
    if hand_size < 1e-6:
        hand_size = 1e-6  # guard against divide-by-zero on a degenerate reading

    features = []
    for dx, dy, dz in rel:
        features.extend([dx / hand_size, dy / hand_size, dz / hand_size])
    return features


def build_csv_header() -> list:
    header = []
    for i in range(NUM_LANDMARKS):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")
    return header
