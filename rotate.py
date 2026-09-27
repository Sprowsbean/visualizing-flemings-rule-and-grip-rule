"""
Hand rotation tracker using FINGERS as axes (right-hand rule)
+ live Three.js 3D viewer at http://localhost:8000 (keep viewer.html in the same folder).
Run: python rotate.py

Axes:
  x = index finger  (red)   -> Roll   (rotation around x, forward)
  y = middle finger (green) -> Pitch  (rotation around y, side; computed via cross product)
  z = thumb         (blue)  -> Yaw    (rotation around z, up)
Rest pose (right hand): index forward, thumb up, middle finger pointing left.

Fleming's right-hand (generator) rule:
  Thumb = Motion (v), First finger = Field (B), Second finger = Current (I)
  Physics: I points along v x B. The viewer draws v x B as an amber arrow.

Controls:
  - Hold AXES POSE ~1s (thumb + index + middle out, ring + pinky curled)
      -> set reference (angles become 0, 0, 0)
  - Press 'c'      -> capture reference instantly (any pose)
  - Hold FIST ~1s  -> clear reference
  - Press 'd'      -> flip depth sign (use if the blue 3D arrow points the wrong way)
  - Press 'q'      -> quit

Use your RIGHT hand.

Install:
  pip install opencv-python mediapipe==0.10.14 scipy numpy
  (mediapipe 0.10.14 works on Python 3.9-3.12)
"""
import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial.transform import Rotation as Rot
import json
import os
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

PORT = 8000
# viewer.html is bundled inside the .exe (PyInstaller) or sits next to the script;
# hand.glb is looked up next to the .exe / script so you can swap models freely.
if getattr(sys, "frozen", False):
    HERE = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    MODEL_DIR = os.path.dirname(sys.executable)
else:
    HERE = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = HERE
# POV transform: camera coords (x = camera's right, y down, z toward you)
# -> your point of view in Three.js (x = your right, y up, z toward your eyes)
P = np.diag([-1.0, -1.0, 1.0])

STATE = {"q": [0, 0, 0, 1], "fingers": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "lm": None,
         "yaw": 0, "pitch": 0, "roll": 0,
         "locked": False, "hand": False}
STATE_LOCK = threading.Lock()


def set_state(**kw):
    with STATE_LOCK:
        STATE.update(kw)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/rot"):
            with STATE_LOCK:
                body = json.dumps(STATE).encode()
            ctype = "application/json"
        elif self.path in ("/", "/index.html"):
            try:
                with open(os.path.join(HERE, "viewer.html"), "rb") as f:
                    body = f.read()
            except FileNotFoundError:
                self.send_error(404, "viewer.html not found next to the script")
                return
            ctype = "text/html; charset=utf-8"
        else:
            # Serve a hand model (e.g. hand.glb) that sits next to this script
            name = os.path.basename(self.path.split("?")[0])
            types = {".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
                     ".bin": "application/octet-stream", ".png": "image/png",
                     ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
            ext = os.path.splitext(name)[1].lower()
            path = os.path.join(MODEL_DIR, name)
            if ext not in types or not os.path.isfile(path):
                self.send_error(404)
                return
            with open(path, "rb") as f:
                body = f.read()
            ctype = types[ext]
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # keep the console quiet


def start_server():
    srv = ThreadingHTTPServer(("localhost", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://localhost:{PORT}"
    print(f"3D viewer running at {url}")
    webbrowser.open(url)
    return srv

HOLD_FRAMES = 30   # ~1 second at 30 fps
SMOOTH = 0.7       # fingertips jitter more, so smooth more
TIPS = [8, 12, 16, 20]   # index, middle, ring, pinky fingertips
PIPS = [6, 10, 14, 18]   # their middle joints


def to_array(landmarks):
    return np.array([[p.x, p.y, p.z] for p in landmarks.landmark])


def finger_states(lm):
    """[index, middle, ring, pinky] -> True if extended."""
    d = lambda i: np.linalg.norm(lm[i] - lm[0])
    return [d(t) > d(p) for t, p in zip(TIPS, PIPS)]


def is_axes_pose(lm):
    idx, mid, ring, pinky = finger_states(lm)
    thumb_out = np.linalg.norm(lm[4] - lm[5]) > np.linalg.norm(lm[3] - lm[5])
    return thumb_out and idx and mid and not ring and not pinky


def is_fist(lm):
    return not any(finger_states(lm))


def finger_dirs(lm):
    """Raw finger directions (NOT forced to 90 deg): columns = index (x), middle (y), thumb (z)."""
    vs = [lm[8] - lm[5], lm[12] - lm[9], lm[4] - lm[2]]
    return np.column_stack([v / np.linalg.norm(v) for v in vs])


def palm_frame(lm):
    """Palm orientation for the 3D plate: x across knuckles, y wrist->middle, z palm normal."""
    x = lm[5] - lm[17]
    y = lm[9] - lm[0]
    z = np.cross(x, y)
    y = np.cross(z, x)
    return np.column_stack([v / np.linalg.norm(v) for v in (x, y, z)])


def finger_frame(lm):
    """Right-hand rule frame: index = x, middle = y, thumb = z (x cross y = z)."""
    z = lm[4] - lm[2]    # thumb: base -> tip
    x = lm[8] - lm[5]    # index: knuckle -> tip
    y = np.cross(z, x)   # points along middle finger
    x = np.cross(y, z)   # force exact 90 degrees
    return np.column_stack([v / np.linalg.norm(v) for v in (x, y, z)])


def draw_axes(img, R, origin, length=90):
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # x=red, y=green, z=blue
    for i, c in enumerate(colors):
        a = R[:, i]
        # x is negated to re-mirror for the flipped display
        end = (int(origin[0] - a[0] * length), int(origin[1] + a[1] * length))
        cv2.arrowedLine(img, origin, end, c, 3, tipLength=0.2)


def draw_progress(img, count, label, color):
    frac = min(count / HOLD_FRAMES, 1.0)
    cv2.putText(img, label, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.rectangle(img, (20, 140), (220, 155), (80, 80, 80), 1)
    cv2.rectangle(img, (20, 140), (20 + int(200 * frac), 155), color, -1)


def draw_legend(img):
    h = img.shape[0]
    items = [("Thumb  = Motion v   (z, Yaw)", (255, 0, 0)),
             ("Index  = Field B    (x, Roll)", (0, 0, 255)),
             ("Middle = Current I  (y, Pitch)", (0, 255, 0))]
    for i, (txt, c) in enumerate(items):
        cv2.putText(img, txt, (20, h - 70 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)


def main():
    server = start_server()
    cap = cv2.VideoCapture(0)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.7,
                           min_tracking_confidence=0.6)
    drawer = mp.solutions.drawing_utils

    R0, ref_hand, smoothed = None, None, None
    pose_hold = fist_hold = 0
    lm, label = None, None
    depth_sign = 1.0    # press d to flip if toward/away looks reversed

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if res.multi_hand_world_landmarks:
            img_lm = res.multi_hand_landmarks[0]
            label = res.multi_handedness[0].classification[0].label
            raw = to_array(res.multi_hand_world_landmarks[0])
            raw[:, 0] *= -1  # undo mirror so geometry matches the real hand
            raw[:, 2] *= depth_sign

            # Smooth landmarks to reduce jitter
            smoothed = raw if smoothed is None else SMOOTH * smoothed + (1 - SMOOTH) * raw
            lm = smoothed
            drawer.draw_landmarks(frame, img_lm, mp_hands.HAND_CONNECTIONS)

            # Switching hands invalidates the reference
            if ref_hand and label != ref_hand:
                R0, ref_hand = None, None

            # Gesture hold counters
            pose_hold = pose_hold + 1 if is_axes_pose(lm) else 0
            fist_hold = fist_hold + 1 if is_fist(lm) else 0

            if R0 is None and pose_hold >= HOLD_FRAMES:
                R0, ref_hand = finger_frame(lm), label
            elif R0 is not None and fist_hold >= HOLD_FRAMES:
                R0, ref_hand, fist_hold = None, None, 0

            # Draw finger axes at the index knuckle
            R = finger_frame(lm)
            knuckle = img_lm.landmark[5]
            F = finger_dirs(lm)   # arrows follow your real fingers
            draw_axes(frame, F, (int(knuckle.x * w), int(knuckle.y * h)))

            # 3D viewer: absolute finger directions from YOUR point of view
            q = Rot.from_matrix(P @ palm_frame(lm)).as_quat()  # palm plate [x, y, z, w]
            set_state(q=q.tolist(), fingers=(P @ F).T.tolist(),
                      lm=(P @ lm.T).T.tolist(),   # all 21 joints for the hand model
                      hand=True)

            cv2.putText(frame, f"Hand: {label}", (w - 160, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if R0 is not None:
                R_rel = R0.T @ R   # rotation in the reference finger frame
                # Standard yaw (z) -> pitch (y) -> roll (x) order
                yaw, pitch, roll = Rot.from_matrix(R_rel).as_euler('ZYX', degrees=True)
                set_state(yaw=float(yaw), pitch=float(pitch),
                          roll=float(roll), locked=True)
                for i, (name, val) in enumerate([("Roll", roll), ("Pitch", pitch), ("Yaw", yaw)]):
                    cv2.putText(frame, f"{name}: {val:6.1f}", (20, 35 + i * 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                if fist_hold > 0:
                    draw_progress(frame, fist_hold, "Resetting...", (0, 0, 255))
            else:
                set_state(yaw=0, pitch=0, roll=0, locked=False)
                cv2.putText(frame, "Hold thumb+index+middle out (or press c)", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if pose_hold > 0:
                    draw_progress(frame, pose_hold, "Locking reference...", (0, 255, 0))
        else:
            smoothed, lm = None, None
            pose_hold = fist_hold = 0
            set_state(hand=False)
            cv2.putText(frame, "No hand detected", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, f"Depth sign: {int(depth_sign):+d}  (d to flip)",
                    (w - 290, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        draw_legend(frame)
        cv2.imshow("Hand Rotation - Finger Axes (3D)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and lm is not None:
            R0, ref_hand = finger_frame(lm), label   # capture reference now
        elif key == ord('d'):
            depth_sign *= -1           # frame changes, so drop old reference
            R0, ref_hand, smoothed = None, None, None
        elif key == ord('q'):
            break

    server.shutdown()
    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
