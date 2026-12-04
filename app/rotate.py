"""
Hand rotation tracker using FINGERS as axes + live Three.js viewer at http://localhost:8000
(viewer.html sits next to this file). Run from the project folder: python app/rotate.py

Two layers:
  WHAT to show  a trained pose classifier (pose_classifier.py, pose_model.pkl) reads the hand
                shape and StateLock (state_lock.py) turns it into a viewer state:
                  0 Idle     open palm / default: only the plane and the hand
                  1 Fleming  thumb + index + middle out: right-hand generator rule
                  2 Wire     fist with the thumb out: right-hand grip rule around a wire
  HOW it moves  finger-shape tracking (unchanged): world landmarks -> One Euro smoothing ->
                finger_dirs_image (image shape + foreshortening) -> finger directions,
                palm rotation, roll/pitch/yaw. The classifier never moves anything.

Axes (state 1):
  x = index finger  (red)   -> Roll   (rotation around x, forward)
  y = middle finger (green) -> Pitch  (rotation around y, side; computed via cross product)
  z = thumb         (blue)  -> Yaw    (rotation around z, up)
Fleming's right-hand (generator) rule: Thumb = Motion (v), First finger = Field (B),
Second finger = Current (I). Physics: I points along v x B (amber arrow in the viewer).

Wire (state 2): thumb = current I along the wire, curled fingers = direction of the circular
field B around it (B = mu0 I / 2 pi r).

The camera view (with its HUD) is shown inside the browser page, in a panel on the left.
Add --window to also open the separate OpenCV camera window:  python app/rotate.py --window

Controls (keys in the browser page, buttons in its camera panel, or keys in the OpenCV window):
  t      switch trigger mode: hold (state lasts while the pose is held, default) / toggle
  c      re-capture the zero reference for roll/pitch/yaw (it is captured on entering state 1)
  0 1 2  force a state (demo / no model yet)
  d      flip depth sign (use if the blue 3D arrow points the wrong way)
  o      show / hide the live diagnostics overlay (scale, hand distance, thumb tilt)
  l      guided diagnostics recording: timed steps with on-screen prompts, stops by itself
         (debug_logs/thumb_*.csv + bones_*.csv); press l again to stop early
  q      quit (OpenCV window only; in the browser use the Quit button, or Ctrl+C in the terminal)

Use your RIGHT hand.

Install:
  pip install -r requirements.txt   (mediapipe 0.10.14 works on Python 3.9-3.12)
"""
import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial.transform import Rotation as Rot
import argparse
import json
import os
import signal
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from hand_tracking import apply_entry_gate, frame_reliability, normalize_landmarks
from pose_classifier import PoseClassifier
from state_lock import STATE_LABEL, STATE_NAMES, StateLock

PORT = 8000
# viewer.html, models/ and assets/ sit next to this script (or inside the .exe bundle).
# A hand.glb or pose_model.pkl placed next to the .exe / script overrides the bundled one.
if getattr(sys, "frozen", False):
    HERE = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    MODEL_DIR = os.path.dirname(sys.executable)
else:
    HERE = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = HERE
ASSET_DIRS = (MODEL_DIR, os.path.join(HERE, "assets"))      # where hand.glb etc. are looked up
POSE_MODEL_NAME = "pose_model.pkl"
# POV transform: camera coords (x = camera's right, y down, z toward you)
# -> your point of view in Three.js (x = your right, y up, z toward your eyes)
P = np.diag([-1.0, -1.0, 1.0])

# ---------------------------------------------------------------------------
# How Python and the browser talk
# ---------------------------------------------------------------------------
# This file does all the seeing and deciding; app/viewer.html only draws. They
# share ONE dictionary, STATE, like a whiteboard:
#   - the camera loop in main() overwrites it every frame (set_state),
#   - a tiny web server (Handler, below) hands it to the browser as JSON when the
#     page asks for GET /rot -- about 30 times a second, on the browser's own timer.
# Neither side waits for the other; the browser always gets the latest results.
# The numbers are ~2 KB per request. The camera picture (with the HUD drawn on it) is
# streamed separately on GET /video, only while the page's camera panel is open.
STATE = {"q": [0, 0, 0, 1], "fingers": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "lm": None,
         "yaw": 0, "pitch": 0, "roll": 0,
         "hidden": [False, False, False],
         "locked": False, "hand": False,
         # viewer state from the pose classifier + StateLock
         "mode": 0, "trigger": "hold", "candidate": None, "progress": 0.0, "fade": 1.0,
         "reliability": 1.0, "frozen": False,
         "label": None, "conf": 0.0, "model": None, "left": False, "changes": 0,   # model: None = still loading
         # camera-panel switches, so the page's buttons show what is on
         "overlay": True, "recording": False, "depth_sign": 1}
STATE_LOCK = threading.Lock()   # the server thread reads STATE while main() writes it

# Camera picture for the page: main() JPEG-encodes each finished frame (only while a page is
# watching) and the /video handler sends it as an MJPEG stream, which an <img> plays directly.
VIDEO = {"jpg": None, "seq": 0, "clients": 0}
VIDEO_COND = threading.Condition()   # wakes the /video handlers when a new frame is ready
STOPPING = threading.Event()         # set on quit, so open /video streams end
JPEG_QUALITY = 75                    # ~40 KB per 640 x 480 frame
# Keys pressed in the page (POST /key) wait here until the camera loop picks them up.
WEB_KEYS = "tc012odlq"
KEY_QUEUE = deque(maxlen=16)


def publish_frame(frame):
    """Hand the finished camera frame to any open /video streams."""
    with VIDEO_COND:
        if VIDEO["clients"] == 0:
            return                  # nobody is watching: skip the JPEG encode
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if ok:
        with VIDEO_COND:
            VIDEO["jpg"] = buf.tobytes()
            VIDEO["seq"] += 1
            VIDEO_COND.notify_all()


def next_web_key():
    """The oldest key pressed in the page, as a key code like cv2.waitKey's, or -1."""
    try:
        return ord(KEY_QUEUE.popleft())
    except IndexError:
        return -1


def set_state(**kw):
    """Write results onto the whiteboard (called from the camera loop)."""
    with STATE_LOCK:
        STATE.update(kw)


class Handler(BaseHTTPRequestHandler):
    """The whole web API, built on Python's standard http.server (no FastAPI needed):
         GET /          -> viewer.html (the page)
         GET /rot       -> STATE as JSON (the live results the page polls)
         GET /video     -> the camera picture with its HUD, as an MJPEG stream
         POST /key?k=t  -> a key pressed in the page (same keys as the camera window)
         GET /hand.glb  -> the 3D hand model (and other model/texture files)"""

    def do_GET(self):
        if self.path.startswith("/video"):
            self._stream_video()
            return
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
            # Serve a hand model (e.g. hand.glb): an override next to the script, else assets/
            name = os.path.basename(self.path.split("?")[0])
            types = {".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
                     ".bin": "application/octet-stream", ".png": "image/png",
                     ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
            ext = os.path.splitext(name)[1].lower()
            path = next((os.path.join(d, name) for d in ASSET_DIRS
                         if os.path.isfile(os.path.join(d, name))), "")
            if ext not in types or not path:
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

    def do_POST(self):
        # The custom header makes a browser refuse to send this from any other website
        # (cross-site requests with custom headers need a CORS permission we never grant).
        if not self.path.startswith("/key") or self.headers.get("X-Viewer") != "1":
            self.send_error(403)
            return
        k = parse_qs(urlparse(self.path).query).get("k", [""])[0]
        if len(k) != 1 or k not in WEB_KEYS:
            self.send_error(400)
            return
        KEY_QUEUE.append(k)
        self.send_response(204)
        self.end_headers()

    def _stream_video(self):
        """Send each new camera frame as one part of a multipart/x-mixed-replace response."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with VIDEO_COND:
            VIDEO["clients"] += 1
            seen = VIDEO["seq"]
        try:
            while not STOPPING.is_set():
                with VIDEO_COND:
                    VIDEO_COND.wait_for(lambda: VIDEO["seq"] != seen or STOPPING.is_set(), timeout=1.0)
                    if VIDEO["seq"] == seen:
                        continue            # no new frame yet (or quitting): check again
                    jpg, seen = VIDEO["jpg"], VIDEO["seq"]
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: %d\r\n\r\n" % len(jpg))
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
        except OSError:
            pass                            # the page closed the stream (tab closed, panel hidden)
        finally:
            with VIDEO_COND:
                VIDEO["clients"] -= 1

    def log_message(self, *args):
        pass  # keep the console quiet


def start_server():
    """Start the web server in a background thread and open the viewer in the browser."""
    srv = ThreadingHTTPServer(("localhost", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://localhost:{PORT}"
    print(f"3D viewer running at {url}")
    webbrowser.open(url)
    return srv



class OneEuro:
    """One Euro filter on the (21, 3) landmark array: heavy smoothing when still, little when moving.
    A fixed EMA either jitters or lags; this adapts the cutoff to hand speed."""
    def __init__(self, min_cutoff=1.5, beta=20.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)   # faster motion -> higher cutoff
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x

    def reset(self):
        self.x = None


def to_array(landmarks):
    return np.array([[p.x, p.y, p.z] for p in landmarks.landmark])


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


def frame_from_dirs(F):
    """Right-hand rule frame from finger directions (columns index, middle, thumb):
    index = x, thumb = z, y = z cross x, x re-crossed for exact 90 deg (x cross y = z).
    Built from directions so the depth-corrected fingers feed roll/pitch/yaw too."""
    z, x = F[:, 2], F[:, 0]
    y = np.cross(z, x)
    x = np.cross(y, z)
    return np.column_stack([v / np.linalg.norm(v) for v in (x, y, z)])


BASE = [5, 9, 2]    # finger direction = tip - base (index, middle, thumb), as in finger_dirs
TIP = [8, 12, 4]
PALM_POLY = [0, 1, 5, 9, 13, 17]
FINGER_NAMES = ["Index", "Middle", "Thumb"]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
SCALE_PCT = 50           # scale = this percentile of (screen length / true length) over all bones.
# Median, not a high percentile: in a fist MediaPipe's 3D model shrinks the first finger segments and
# the knuckle spacing, so their ratios jump ~3x (logged: 4000-5900 vs ~1600 px/m). The 85th percentile
# picked those, doubled the scale, and made every finger read as pointing at the camera.
FLAT_DEG = 15.0          # tilts below this read as flat: screen-length noise can't invent depth
FOCAL_FRAC = 0.85        # webcam focal length ~0.85 x frame width (~60 deg field of view)
PROP_DECAY = 0.998       # learned finger proportion drifts toward what is seen (~3 s to adapt 18%)
PROP_MIN, PROP_MAX = 0.8, 1.15   # a finger held at the camera for long can only drift this far


class FingerProportions:
    """Your fingers vs MediaPipe's average hand model, per finger (index, middle, thumb).

    If your thumb is 18% shorter than the model's, a flat thumb looks 'short' and would read as
    tilted ~35 deg. A finger is longest on screen when it lies flat, so we keep the longest
    screen/model ratio seen recently (slowly forgetting) and measure tilt against that."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.k = [1.0, 1.0, 1.0]

    def update(self, i, ratio):
        self.k[i] = float(np.clip(max(self.k[i] * PROP_DECAY, ratio), PROP_MIN, PROP_MAX))
        return self.k[i]


def finger_dirs_image(lm, img_pts, f_px, center, props=None, debug=None):
    """Finger directions with depth from the 2D image (columns index, middle, thumb).

    MediaPipe's world depth/rotation is unreliable (fingers at the camera get squashed flat, flat
    fingers get fake tilt), but its bone *lengths* are good and the image is good. So:
      - scale (pixels per metre): a bone can only look shorter on screen than it is, never longer,
        and of 21 bones some always lie nearly flat -> high percentile of screen/true length,
      - on-screen direction: straight from the image,
      - tilt: how much shorter the finger looks than its true length (perspective-corrected),
      - toward/away sign: MediaPipe's (it gets the sign right, just not the size).
    f_px: focal length in pixels (guessed from the frame width), center: image centre,
    props: FingerProportions, so 'flat' means your finger's own length, not the model's.
    debug: optional list; per-finger intermediate values are appended to it (diagnostics only)."""
    ratios = [np.linalg.norm(img_pts[a] - img_pts[b]) / max(np.linalg.norm(lm[a] - lm[b]), 1e-6)
              for a, b in BONES]
    s = float(np.percentile(ratios, SCALE_PCT))          # pixels per metre at the hand
    if s <= 0:
        return finger_dirs(lm)
    Z0 = f_px / s                                          # hand distance from the camera (metres)
    if debug is not None:
        debug.append({"scale": s, "Z0": Z0, "f_px": f_px, "ratios": ratios})
    z_mid = lm[:, 2].mean()
    back = lambda p, z: (p - center) * (Z0 + z) / f_px    # pixel -> metres at depth z (perspective)
    cols = []
    for i, (b, t) in enumerate(zip(BASE, TIP)):
        d3 = lm[t] - lm[b]
        L = np.linalg.norm(d3)                             # MediaPipe's finger length (model-sized)
        sign = 1.0 if d3[2] >= 0 else -1.0
        zb = lm[b, 2] - z_mid
        zt = zb
        if props is not None:                              # rescale to YOUR finger's flat length
            dx, dy = back(img_pts[t], zb) - back(img_pts[b], zb)
            L *= props.update(i, np.hypot(dx, dy) / max(L, 1e-9))
        for _ in range(3):   # a closer tip looks bigger, so tilt and tip depth are solved together
            dx, dy = back(img_pts[t], zt) - back(img_pts[b], zb)
            inplane = np.hypot(dx, dy)
            true_tilt = np.arccos(np.clip(inplane / max(L, 1e-9), 0.0, 1.0))
            zt = zb + sign * L * np.sin(true_tilt)
        tilt = max(np.degrees(true_tilt) - FLAT_DEG, 0.0) * 90.0 / (90.0 - FLAT_DEG)   # soft dead zone
        t_rad = np.radians(tilt)
        ux, uy = (dx / inplane, dy / inplane) if inplane > 1e-9 else (0.0, 0.0)
        v = np.array([-ux * np.cos(t_rad), uy * np.cos(t_rad), sign * np.sin(t_rad)])  # world x un-mirrored
        cols.append(v / max(np.linalg.norm(v), 1e-9))
        if debug is not None:
            debug.append({"inplane": float(inplane), "L": float(L),
                          "k": float(props.k[i]) if props is not None else 1.0,
                          "true_tilt": float(np.degrees(true_tilt)), "tilt": float(tilt),
                          "sign": sign, "mp_dir": (d3 / max(np.linalg.norm(d3), 1e-9)).tolist()})
    return np.column_stack(cols)


def hidden_fingers(img_pts):
    """Tip clearly inside the palm outline on screen -> the finger is probably behind the hand."""
    poly = img_pts[PALM_POLY].astype(np.float32)
    palm_w = max(np.linalg.norm(img_pts[5] - img_pts[17]), 1.0)
    return [bool(cv2.pointPolygonTest(poly, tuple(map(float, img_pts[t])), True) > 0.08 * palm_w)
            for t in TIP]


def draw_axes(img, R, origin, length=90):
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # x=red, y=green, z=blue
    for i, c in enumerate(colors):
        a = R[:, i]
        # x is negated to re-mirror for the flipped display
        end = (int(origin[0] - a[0] * length), int(origin[1] + a[1] * length))
        cv2.arrowedLine(img, origin, end, c, 3, tipLength=0.2)


def draw_progress(img, frac, label, color):
    frac = min(max(frac, 0.0), 1.0)
    cv2.putText(img, label, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.rectangle(img, (20, 140), (220, 155), (80, 80, 80), 1)
    cv2.rectangle(img, (20, 140), (20 + int(200 * frac), 155), color, -1)


LEGENDS = {
    1: [("Thumb  = Motion v   (z, Yaw)", (255, 0, 0)),
        ("Index  = Field B    (x, Roll)", (0, 0, 255)),
        ("Middle = Current I  (y, Pitch)", (0, 255, 0))],
    2: [("Thumb  = Current I along the wire", (0, 255, 0)),
        ("Curled fingers = Field B around it", (0, 0, 255))],
}
MODE_COLORS = {0: (200, 200, 200), 1: (0, 255, 0), 2: (255, 160, 0)}


def draw_legend(img, mode):
    h = img.shape[0]
    items = LEGENDS.get(mode, [])
    for i, (txt, c) in enumerate(items):
        cv2.putText(img, txt, (20, h - 70 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)


VIEW_AXIS_NAMES = [("right", "left"), ("up", "down"), ("toward you", "AT CAMERA")]


def draw_diagnostics(img, diag):
    """Live overlay ('o'): the numbers behind the thumb / wire direction, so you can watch them move."""
    x0, y0 = 10, 175
    lines = []
    if diag is None:
        lines.append(("diagnostics: no hand", (200, 200, 200)))
    else:
        th, v = diag["thumb"], diag["thumb_view"]
        k = int(np.argmax(np.abs(v)))
        axis = VIEW_AXIS_NAMES[k][0 if v[k] > 0 else 1]
        flat_px = th["L"] * diag["scale"]                     # how long the thumb would look lying flat
        lines += [
            (f"scale {diag['scale']:.0f} px/m  -> hand ~{diag['Z0'] * 100:.0f} cm away", (255, 255, 255)),
            (f"thumb on screen {diag['thumb_px']:.0f}px / flat ~{flat_px:.0f}px", (255, 255, 255)),
            (f"thumb tilt {th['tilt']:.0f} deg ({'toward' if th['sign'] < 0 else 'away from'} camera)",
             (0, 255, 255)),
            (f"thumb dir x{v[0]:+.2f} y{v[1]:+.2f} z{v[2]:+.2f} -> {axis}", (0, 255, 0)),
        ]
        b, t = diag["base"].astype(int), diag["tip"].astype(int)
        cv2.arrowedLine(img, tuple(b), tuple(t), (0, 255, 255), 3, tipLength=0.25)
    box_h = 8 + 22 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0 - 5, y0 - 18), (x0 + 395, y0 - 18 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (x0, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.putText(img, "o: hide diagnostics", (x0, y0 + len(lines) * 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (180, 180, 180), 1, cv2.LINE_AA)


class GuidedRecording:
    """'l': a timed, self-stopping diagnostics recording. Steps run in a fixed order with an
    on-screen prompt; each gets PREP_SEC of 'get ready' (not logged) then its recording time.
    Every row is tagged with its step, and each run gets its own timestamped files."""

    # Both thumb-up steps should read as UP: only the fist turns, the thumb (= the wire) does not.
    STEPS = [("palm", "Open palm to camera", 4.0),     # (id in the CSV, on-screen prompt, seconds)
             ("thumb_up_side", "Fist, thumb UP, side to camera", 4.0),
             ("thumb_up_nail", "Fist, thumb UP, nail to camera", 4.0),
             ("thumb_down", "Fist, thumb DOWN", 4.0)]
    PREP_SEC = 2.0
    DONE_SHOW_SEC = 2.5
    FOLDER = "debug_logs"

    def __init__(self, now):
        os.makedirs(self.FOLDER, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.thumb_path = os.path.join(self.FOLDER, f"thumb_{stamp}.csv")
        self.bones_path = os.path.join(self.FOLDER, f"bones_{stamp}.csv")
        self.thumb = open(self.thumb_path, "w")
        self.bones = open(self.bones_path, "w")
        self.thumb.write("step,t,mode,thumb_hidden,screen_px,inplane_m,L_m,k,true_tilt,tilt,sign,"
                         "mp_x,mp_y,mp_z,view_x,view_y,view_z\n")
        self.bones.write("step,t,mode,w,f_px,scale,Z0," + ",".join(f"b{a}_{b}" for a, b in BONES) + "\n")
        self.start = now
        self.finished_at = None
        self.rows = {step_id: 0 for step_id, _, _ in self.STEPS}

    def phase(self, now):
        """(step index, step id, 'prep' | 'rec' | 'done', seconds left in this phase)."""
        t = now - self.start
        for i, (step_id, _, rec_sec) in enumerate(self.STEPS):
            if t < self.PREP_SEC:
                return i, step_id, "prep", self.PREP_SEC - t
            t -= self.PREP_SEC
            if t < rec_sec:
                return i, step_id, "rec", rec_sec - t
            t -= rec_sec
        return len(self.STEPS), "", "done", 0.0

    def log(self, now, mode, hidden, img_pts, F, dbg, w):
        _, name, kind, _ = self.phase(now)
        if kind != "rec" or dbg is None or len(dbg) != 4:
            return
        sc, th = dbg[0], dbg[3]
        vf = P @ F[:, 2]
        self.bones.write(f"{name},{now:.3f},{mode},{w},{sc['f_px']:.0f},{sc['scale']:.0f},{sc['Z0']:.3f},"
                         + ",".join(f"{r:.0f}" for r in sc["ratios"]) + "\n")
        self.thumb.write(f"{name},{now:.3f},{mode},{int(hidden[2])},"
                         f"{np.linalg.norm(img_pts[4] - img_pts[2]):.1f},{th['inplane']:.4f},"
                         f"{th['L']:.4f},{th['k']:.3f},{th['true_tilt']:.1f},{th['tilt']:.1f},"
                         f"{th['sign']:+.0f},{th['mp_dir'][0]:.2f},{th['mp_dir'][1]:.2f},"
                         f"{th['mp_dir'][2]:.2f},{vf[0]:.2f},{vf[1]:.2f},{vf[2]:.2f}\n")
        self.rows[name] += 1

    def close(self):
        if not self.thumb.closed:
            self.thumb.close()
            self.bones.close()

    def update(self, now):
        """Close the files when the last step ends. Returns False once the 'done' message has shown."""
        if self.phase(now)[2] == "done":
            if self.finished_at is None:
                self.finished_at = now
                self.close()
                print(f"recording done -> {self.thumb_path}  rows per step: {self.rows}")
            return now - self.finished_at < self.DONE_SHOW_SEC
        return True

    def draw(self, img, now):
        i, _, kind, left = self.phase(now)
        name = self.STEPS[i][1] if i < len(self.STEPS) else ""
        w = img.shape[1]
        if kind == "done":
            text, color = f"Recording done - saved {self.thumb_path}", (0, 255, 0)
        elif kind == "prep":
            text, color = f"Step {i + 1}/{len(self.STEPS)}: {name} - GET READY {left:.1f}", (0, 200, 255)
        else:
            text, color = f"Step {i + 1}/{len(self.STEPS)}: {name} - REC {left:.1f}s", (0, 0, 255)
        cv2.rectangle(img, (0, 285), (w, 325), (0, 0, 0), -1)   # below the diagnostics box
        cv2.putText(img, text, (12, 312), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        if kind == "rec" and int(now * 2) % 2 == 0:
            cv2.circle(img, (w - 20, 305), 8, (0, 0, 255), -1)


def find_pose_model():
    """pose_model.pkl next to the .exe / script (override), else models/pose_model.pkl."""
    for folder in (MODEL_DIR, os.path.join(HERE, "models")):
        path = os.path.join(folder, POSE_MODEL_NAME)
        if os.path.isfile(path):
            return path
    return os.path.join(MODEL_DIR, POSE_MODEL_NAME)


def main():
    """The camera loop. Per frame:
      1. grab a frame, find the hand's 21 landmarks (MediaPipe)
      2. HOW IT MOVES: smooth the landmarks, finger directions with depth from foreshortening
      3. WHAT TO SHOW: classify the pose, apply the entry gate, score how trustworthy the frame is
      4. StateLock turns those into the state on screen (0 Idle, 1 Fleming, 2 Wire)
      5. write everything to STATE for the browser, draw the HUD on the camera frame and
         send that frame to the page's camera panel (and the OpenCV window with --window)
    """
    parser = argparse.ArgumentParser(description="Hand tracker + live 3D viewer at http://localhost:8000")
    parser.add_argument("--window", action="store_true",
                        help="also show the separate OpenCV camera window (the page shows the camera anyway)")
    args = parser.parse_args()
    show_window = args.window
    # Ctrl+C in the terminal ends the loop normally, so the camera and any recording are closed
    signal.signal(signal.SIGINT, lambda *_: STOPPING.set())

    server = start_server()
    cap = cv2.VideoCapture(0)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.7,
                           min_tracking_confidence=0.6)
    drawer = mp.solutions.drawing_utils

    classifier = PoseClassifier(find_pose_model())
    lock = StateLock("hold")
    if not classifier.ready:
        print(f"{POSE_MODEL_NAME} not found: staying in Idle. Train it with\n"
              f"  python training/train_classifier.py\n"
              f"or force a state with the 0 / 1 / 2 keys.")
    set_state(model=classifier.ready, trigger=lock.mode)

    R0 = None           # zero reference for roll/pitch/yaw, only while in state 1
    smoother = OneEuro()
    props = FingerProportions()
    F = None
    lm, label = None, None
    depth_sign = 1.0    # press d to flip if toward/away looks reversed
    prev_mode = lock.state
    recording = None    # 'l' starts a guided, self-stopping diagnostics recording (debug_logs/)
    overlay = True      # 'o' toggles the live diagnostics overlay in this window
    diag = None
    prev_img_pts = None  # last frame's landmarks, for the reliability score's wobble cue
    # Fingers whose visibility matters for the state being held (hand_tracking.frame_reliability)
    watch_by_state = {0: (), 1: ("index", "middle", "thumb"), 2: ("thumb",)}

    while cap.isOpened() and not STOPPING.is_set():
        # 1. Grab a frame and find the hand ------------------------------------------------
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.perf_counter()

        probs, hidden, left, reliability = None, None, False, 1.0
        if res.multi_hand_world_landmarks:
            img_lm = res.multi_hand_landmarks[0]
            handed = res.multi_handedness[0].classification[0]
            new_label = handed.label
            if label and new_label != label:
                props.reset()   # switching hands: learned finger proportions no longer apply
            label = new_label
            left = label == "Left"
            raw = to_array(res.multi_hand_world_landmarks[0])
            raw[:, 0] *= -1  # undo mirror so geometry matches the real hand
            raw[:, 2] *= depth_sign

            # 2. HOW IT MOVES -------------------------------------------------------------------
            # Smooth landmarks: steady when still, responsive when moving
            lm = smoother(raw, now)
            drawer.draw_landmarks(frame, img_lm, mp_hands.HAND_CONNECTIONS)

            # Finger directions: screen shape + foreshortening (reliable) instead of raw MediaPipe depth
            img_pts = np.array([[p.x * w, p.y * h] for p in img_lm.landmark])
            dbg = [] if (recording is not None or overlay) else None
            F = finger_dirs_image(lm, img_pts, FOCAL_FRAC * w, np.array([w / 2, h / 2]), props, dbg)
            hidden = hidden_fingers(img_pts)
            if recording is not None:
                recording.log(now, lock.state, hidden, img_pts, F, dbg, w)
            diag = None
            if dbg is not None and len(dbg) == 4:
                diag = {"scale": dbg[0]["scale"], "Z0": dbg[0]["Z0"], "thumb": dbg[3],
                        "thumb_px": float(np.linalg.norm(img_pts[4] - img_pts[2])),
                        "thumb_view": P @ F[:, 2], "base": img_pts[2], "tip": img_pts[4]}

            # 3. WHAT TO SHOW -------------------------------------------------------------------
            # Classify the hand shape (image landmarks, as collected). Right hand only.
            # How far to trust this frame: an occluded or edge-on hand is not evidence for a change.
            # A pose may only START when its defining fingers are in place (entry gate).
            if not left:
                features = normalize_landmarks(img_lm, "Right")
                probs = apply_entry_gate(classifier.probabilities(img_lm, "Right"), features,
                                         holding=STATE_LABEL.get(lock.state))
                reliability, _ = frame_reliability(
                    img_pts, features, (w, h), prev_img_pts,
                    handed.score, watch_by_state[lock.state])
            prev_img_pts = img_pts
        else:
            lm = F = None
            diag = None
            prev_img_pts = None
            smoother.reset()

        # 4. Decide the state. StateLock keeps a running belief and only changes the state once
        #    it is sure; untrustworthy frames count less (or not at all), so a hidden finger does
        #    not flip it. probs=None (no hand) counts as "not holding the pose".
        mode = lock.update(probs, now, reliability)

        # Zero reference follows state 1: captured on entry, dropped on exit
        if mode != prev_mode:
            R0 = frame_from_dirs(F) if (mode == 1 and F is not None) else None
        if mode == 1 and R0 is None and F is not None:
            R0 = frame_from_dirs(F)
        prev_mode = mode

        # 5. Publish: everything the browser needs goes onto the whiteboard -------------------
        top = max(probs, key=probs.get) if probs else None
        set_state(mode=mode, trigger=lock.mode, candidate=lock.candidate,
                  progress=round(lock.progress, 3), fade=round(lock.fade, 3),
                  label=top, conf=round(probs[top], 3) if top else 0.0,
                  reliability=round(reliability, 2), frozen=lock.frozen,
                  left=left, changes=lock.changes)

        if F is not None:
            R = frame_from_dirs(F)
            knuckle = img_lm.landmark[5]
            if mode == 1:
                draw_axes(frame, F, (int(knuckle.x * w), int(knuckle.y * h)))   # your fingers, depth-corrected
            hid_names = [n for n, e in zip(FINGER_NAMES, hidden) if e]
            if hid_names and mode == 1:
                cv2.putText(frame, "Hidden: " + ", ".join(hid_names) + " (check paused)", (20, h - 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

            # 3D viewer: absolute finger directions from YOUR point of view (P flips the camera's
            # axes to yours), plus all 21 joints so the browser can pose its 3D hand model
            q = Rot.from_matrix(P @ palm_frame(lm)).as_quat()  # palm plate [x, y, z, w]
            set_state(q=q.tolist(), fingers=(P @ F).T.tolist(),
                      lm=(P @ lm.T).T.tolist(),   # all 21 joints for the hand model
                      hidden=hidden,
                      hand=True)

            if mode == 1 and R0 is not None:
                R_rel = R0.T @ R   # rotation in the reference finger frame
                # Standard yaw (z) -> pitch (y) -> roll (x) order
                yaw, pitch, roll = Rot.from_matrix(R_rel).as_euler('ZYX', degrees=True)
                set_state(yaw=float(yaw), pitch=float(pitch), roll=float(roll), locked=True)
                for i, (name, val) in enumerate([("Roll", roll), ("Pitch", pitch), ("Yaw", yaw)]):
                    cv2.putText(frame, f"{name}: {val:6.1f}", (20, 35 + i * 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                set_state(yaw=0, pitch=0, roll=0, locked=False)
        else:
            set_state(hand=False, locked=mode == 1 and R0 is not None)
            cv2.putText(frame, "No hand detected", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # HUD: state, classifier reading, switch progress
        cv2.putText(frame, f"State {mode}: {STATE_NAMES[mode]}", (w - 260, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, MODE_COLORS[mode], 2)
        cv2.putText(frame, f"Trigger: {lock.mode} (t)", (w - 260, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if not classifier.ready:
            cv2.putText(frame, "No pose_model.pkl - keys 0/1/2", (w - 260, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        elif left:
            cv2.putText(frame, "Left hand: right only", (w - 260, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        elif top:
            cv2.putText(frame, f"Pose: {top} {probs[top]:.2f}", (w - 260, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            held = "  (state frozen)" if lock.frozen else ""
            cv2.putText(frame, f"Trust: {reliability:.2f}{held}", (w - 260, 98),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255) if lock.frozen else (200, 200, 200), 1)
        if lock.candidate is not None and lock.progress > 0:
            draw_progress(frame, lock.progress, f"Switching to {STATE_NAMES[lock.candidate]}...",
                          MODE_COLORS[lock.candidate])
        elif lock.fade < 1.0:
            draw_progress(frame, lock.fade, "Releasing...", (0, 0, 255))

        cv2.putText(frame, f"Depth sign: {int(depth_sign):+d}  (d to flip)",
                    (w - 290, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if overlay:
            draw_diagnostics(frame, diag)
        if recording is not None:
            if recording.update(now):
                recording.draw(frame, now)
            else:
                recording = None
        draw_legend(frame, mode)
        set_state(overlay=overlay, recording=recording is not None, depth_sign=int(depth_sign))
        publish_frame(frame)                     # the page's camera panel

        # Keys: from the OpenCV window (with --window), else the oldest one pressed in the page
        key = -1
        if show_window:
            cv2.imshow("Hand Rotation - Finger Axes (3D)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                key = -1
        if key < 0:
            key = next_web_key()
        if key == ord('c') and F is not None and mode == 1:
            R0 = frame_from_dirs(F)   # re-capture reference now
        elif key == ord('t'):
            lock.toggle_mode()
        elif key in (ord('0'), ord('1'), ord('2')):
            lock.force(key - ord('0'))
        elif key == ord('d'):
            depth_sign *= -1           # frame changes, so drop old reference
            R0 = None
            smoother.reset()
            props.reset()
        elif key == ord('o'):
            overlay = not overlay
        elif key == ord('l'):
            if recording is None:
                recording = GuidedRecording(now)
                print(f"guided recording started -> {recording.thumb_path}")
            else:                       # pressed again mid-run: stop early, keep what was logged
                recording.close()
                print(f"recording stopped early -> {recording.thumb_path}  rows per step: {recording.rows}")
                recording = None
        elif key == ord('q'):
            break

    if recording is not None:
        recording.close()
    STOPPING.set()                           # end any open /video streams
    with VIDEO_COND:
        VIDEO_COND.notify_all()
    server.shutdown()
    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
