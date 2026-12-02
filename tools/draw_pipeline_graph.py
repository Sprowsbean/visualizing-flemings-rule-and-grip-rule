"""Draw docs/pipeline_graph.png: every function one camera frame passes through, MediaPipe-graph style.

Each box is one function from the code (name in monospace) with a one-line description; inputs are
the ports on its top edge, outputs on its bottom edge. Wires take the colour of the box that made the
data. Rerun after changing the pipeline:  python tools/draw_pipeline_graph.py
"""
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "pipeline_graph.png")

STAGES = {   # colour per kind of work
    "source":  ("#d99a00", "Camera / screen"),
    "pre":     ("#2f74b5", "Preprocessing"),
    "geom":    ("#2e8b57", "Geometry: how it moves"),
    "pred":    ("#7c4dbd", "Prediction: what to show"),
    "decide":  ("#d9771a", "Decision: post-processing"),
    "publish": ("#5f6673", "Publish to browser"),
    "browser": ("#0e8c8c", "Browser: visualization"),
}
H = 2.0      # node height (inches)

fig = plt.figure(figsize=(24, 44.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-0.6, 23.4)
ax.set_ylim(44.6, 0)          # y grows downward, like the frame flows
ax.axis("off")

nodes = {}


def node(key, stage, cx, y, w, name, desc, ins=(), outs=(), h=H):
    """ins / outs: [(label, x)] port positions in absolute x."""
    col = STAGES[stage][0]
    x0 = cx - w / 2
    ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=col + "14", ec=col, lw=2.4, zorder=3))
    ports = {}
    for label, px in ins:
        ax.add_patch(Rectangle((px - 0.09, y - 0.09), 0.18, 0.18, fc=col, ec="none", zorder=5))
        ax.text(px, y + 0.3, label, ha="center", va="center", fontsize=10.5, color="#333", zorder=6)
        ports["in:" + label] = (px, y)
    for label, px in outs:
        ax.add_patch(Rectangle((px - 0.09, y + h - 0.09), 0.18, 0.18, fc=col, ec="none", zorder=5))
        ax.text(px, y + h - 0.27, label, ha="center", va="center", fontsize=10.5, color="#333", zorder=6)
        ports["out:" + label] = (px, y + h)
    name_y = y + (0.78 if ins else 0.5)
    if not desc:
        name_y = y + h / 2
    ax.text(cx, name_y, name, ha="center", va="center", fontsize=13.5, fontweight="bold",
            family="monospace", color="#111", zorder=6)
    lines = textwrap.wrap(desc, int(w / 0.085)) if desc else []
    for i, line in enumerate(lines[:2]):
        ax.text(cx, name_y + 0.36 + i * 0.27, line, ha="center", va="center", fontsize=10.5,
                color="#555", zorder=6)
    nodes[key] = {"ports": ports, "col": col}


def wire(src, out, dst, inp, lane=None, o1=0.35, o2=0.35):
    """Orthogonal wire from src's output port to dst's input port, optionally via a vertical lane."""
    x1, y1 = nodes[src]["ports"]["out:" + out]
    x2, y2 = nodes[dst]["ports"]["in:" + inp]
    col = nodes[src]["col"]
    if lane is None:
        pts = [(x1, y1), (x1, y1 + o1), (x2, y1 + o1), (x2, y2)] if x1 != x2 else [(x1, y1), (x2, y2)]
    else:
        pts = [(x1, y1), (x1, y1 + o1), (lane, y1 + o1), (lane, y2 - o2), (x2, y2 - o2), (x2, y2)]
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=col, lw=2.2, solid_joinstyle="miter", zorder=2)
    ax.add_patch(Polygon([(x2 - 0.11, y2 - 0.3), (x2 + 0.11, y2 - 0.3), (x2, y2 - 0.1)],
                         fc=col, ec="none", zorder=4))


def band(y0, y1, text):
    ax.add_patch(FancyBboxPatch((-0.45, y0), 23.7, y1 - y0, boxstyle="round,pad=0,rounding_size=0.3",
                                fc="#f4f5f7", ec="#d5d8de", lw=1.5, zorder=0))
    ax.text(-0.2, y0 + 0.35, text, ha="left", va="center", fontsize=13, fontweight="bold", color="#5f6673")


# ---------- title + legend ----------
ax.text(-0.3, 0.75, "One camera frame through the Fleming / Grip Rule visualizer: every function, in order",
        fontsize=24, fontweight="bold", color="#111", va="center")
ax.text(-0.3, 1.45, "Inputs enter at the top of a box, outputs leave at the bottom. "
        "A wire has the colour of the box that made its data.", fontsize=13, color="#555", va="center")
for i, (stage, (col, label)) in enumerate(STAGES.items()):
    lx, ly = 15.6 + (i % 2) * 3.9, 2.2 + (i // 2) * 0.45
    ax.add_patch(Rectangle((lx, ly - 0.13), 0.26, 0.26, fc=col + "33", ec=col, lw=2))
    ax.text(lx + 0.4, ly, label, fontsize=11.5, va="center", color="#333")

# ---------- Python ----------
band(4.0, 25.1, "PYTHON   app/rotate.py   about 30 frames a second")

node("cam", "source", 11, 2.0, 3.0, "Camera", "", outs=[("FRAME", 11)], h=1.2)
node("mp", "pre", 11, 5.0, 17.4, "mp.Hands.process(cv2.flip(frame))",
     "MediaPipe's hand model: finds the hand in the mirrored picture and returns 21 landmarks twice",
     ins=[("FRAME", 11)], outs=[("WORLD_LM (m)", 4.5), ("IMG_LM (0-1)", 11), ("SCORE", 15.6)])

R2 = 8.0
node("euro", "pre", 4.5, R2, 4.4, "to_array → OneEuro",
     "undo the mirror (x → -x), then smooth the jitter",
     ins=[("WORLD_LM", 4.5)], outs=[("LM", 4.5)])
node("px", "pre", 11, R2, 3.6, "img_lm × (w, h)", "landmarks in pixels",
     ins=[("IMG_LM", 11)], outs=[("IMG_PTS", 11)])
node("norm", "pre", 19.5, R2, 4.2, "normalize_landmarks",
     "wrist = origin, divide by the palm span: 63 numbers",
     ins=[("IMG_LM", 19.5)], outs=[("FEATURES", 19.5)])

R3 = 11.0
node("palm", "geom", 2.0, R3, 3.0, "palm_frame", "palm rotation from wrist + knuckles",
     ins=[("LM", 2.0)], outs=[("R_PALM", 2.0)])
node("dirs", "geom", 6.6, R3, 4.2, "finger_dirs_image",
     "depth from foreshortening: tilt = arccos(seen / true length)",
     ins=[("LM", 5.6), ("IMG_PTS", 7.6)], outs=[("F", 6.6)])
node("hid", "geom", 11, R3, 3.2, "hidden_fingers", "fingertip inside the palm outline?",
     ins=[("IMG_PTS", 11)], outs=[("HIDDEN", 11)])
node("rel", "decide", 15.3, R3, 4.0, "frame_reliability",
     "trust 0-1 = palm × occlusion × motion × border × score",
     ins=[("IMG_PTS", 14.0), ("SCORE", 15.6), ("FEATURES", 16.75)], outs=[("RELIABILITY", 15.3)])
node("shape", "pre", 20.3, R3, 3.8, "pose_shape_features",
     "19 rotation-free numbers: curls, reach, thumb-out, angles",
     ins=[("FEATURES", 20.3)], outs=[("SHAPE", 20.3)])

R4 = 14.0
node("frame", "geom", 6.6, R4, 4.2, "frame_from_dirs",
     "right-hand frame: index = x, thumb = z, y = z × x",
     ins=[("F", 6.6)], outs=[("R", 6.6)])
node("clf", "pred", 20.3, R4, 3.8, "PoseClassifier",
     "StandardScaler → MLP (64 ReLU) → softmax",
     ins=[("SHAPE", 20.3)], outs=[("PROBS", 20.3)])

R5 = 17.0
node("euler", "geom", 6.6, R5, 4.2, "as_euler('ZYX')",
     "R0^T R: roll, pitch, yaw since entering Fleming",
     ins=[("R", 6.6)], outs=[("ROLL PITCH YAW", 6.6)])
node("gate", "decide", 20.3, R5, 3.8, "apply_entry_gate",
     "a pose may only START if its fingers fit; else → none",
     ins=[("PROBS", 19.6), ("SHAPE", 21.1)], outs=[("PROBS", 20.3)])

R6 = 20.0
node("lock", "decide", 17.0, R6, 4.6, "StateLock.update",
     "belief filter: enter at 0.8, leave at 0.35, freeze on low trust",
     ins=[("RELIABILITY", 15.3), ("PROBS", 18.6)], outs=[("MODE", 16.2), ("FADE", 17.8)])

R7 = 22.9
node("pub", "publish", 11, R7, 21.2, "set_state → STATE   (GET /rot)",
     "P = diag(-1, -1, 1) turns camera axes into yours (x right, y up, z toward you); sent as JSON",
     ins=[("LM", 0.95), ("R_PALM", 2.0), ("F", 4.0), ("ROLL PITCH YAW", 6.6), ("HIDDEN", 11),
          ("MODE", 16.2), ("FADE", 17.8)], outs=[("JSON ~2 KB", 11)], h=1.9)

wire("cam", "FRAME", "mp", "FRAME")
wire("mp", "WORLD_LM (m)", "euro", "WORLD_LM")
wire("mp", "IMG_LM (0-1)", "px", "IMG_LM")
wire("mp", "IMG_LM (0-1)", "norm", "IMG_LM", o1=0.5)
wire("mp", "SCORE", "rel", "SCORE")
wire("euro", "LM", "palm", "LM", o1=0.4)
wire("euro", "LM", "dirs", "LM", o1=0.4)
wire("euro", "LM", "pub", "LM", lane=-0.25, o1=0.4, o2=0.4)
wire("px", "IMG_PTS", "dirs", "IMG_PTS", o1=0.6)
wire("px", "IMG_PTS", "hid", "IMG_PTS")
wire("px", "IMG_PTS", "rel", "IMG_PTS", o1=0.6)
wire("norm", "FEATURES", "rel", "FEATURES", o1=0.4)
wire("norm", "FEATURES", "shape", "FEATURES", o1=0.4)
wire("dirs", "F", "frame", "F")
wire("dirs", "F", "pub", "F", lane=4.0, o1=0.45, o2=0.5)
wire("palm", "R_PALM", "pub", "R_PALM")
wire("frame", "R", "euler", "R")
wire("euler", "ROLL PITCH YAW", "pub", "ROLL PITCH YAW")
wire("hid", "HIDDEN", "pub", "HIDDEN")
wire("shape", "SHAPE", "clf", "SHAPE")
wire("shape", "SHAPE", "gate", "SHAPE", lane=22.65, o1=0.45, o2=0.45)
wire("clf", "PROBS", "gate", "PROBS", o1=0.4)
wire("rel", "RELIABILITY", "lock", "RELIABILITY")
wire("gate", "PROBS", "lock", "PROBS", o1=0.45)
wire("lock", "MODE", "pub", "MODE")
wire("lock", "FADE", "pub", "FADE")

# ---------- link ----------
ax.text(11.3, 25.75, "HTTP  GET localhost:8000/rot  every 33 ms", fontsize=12.5, color="#5f6673",
        va="center", fontweight="bold")

# ---------- Browser ----------
band(26.4, 42.0, "BROWSER   app/viewer.html   about 60 frames a second")

B1 = 27.4
node("poll", "browser", 11, B1, 6.4, "poll()", "fetch('/rot') and keep the newest numbers",
     ins=[("JSON", 11)], outs=[("Q", 8.4), ("FINGERS", 9.9), ("LM", 11.6), ("MODE FADE", 13.3)])
B2 = 30.4
node("anim", "browser", 10.2, B2, 7.0, "animate() + cleanFingers()",
     "ease toward new values, 5° dead zone, snap to 1 of 48 axis sets",
     ins=[("Q", 8.4), ("FINGERS", 9.9), ("LM", 11.6)], outs=[("FINGERSHOW", 8.0), ("LM", 12.9)])
B3 = 33.4
node("gen", "browser", 4.3, B3, 4.6, "updateGenerator()",
     "mode 1: I = v × B, EMF = sin(angle), check the middle finger",
     ins=[("B I v", 4.3)], outs=[("ARROWS", 4.3)])
node("wire", "browser", 10.0, B3, 4.4, "updateWire()",
     "mode 2: thumb → nearest of 6 axes; field rings around it",
     ins=[("THUMB", 10.0)], outs=[("WIRE", 9.0), ("WIREDIR", 11.0)])
B4 = 36.4
node("prior", "browser", 15.6, B4, 5.2, "applyPosePriors()",
     "template fingers blended in by fade; wire thumb along WIREDIR",
     ins=[("LM", 13.6), ("WIREDIR", 15.4), ("MODE FADE", 17.2)], outs=[("POSE", 15.6)])
B5 = 39.4
node("rig", "browser", 11, B5, 10.6, "updateRig() + renderer.render()",
     "turn each bone of hand.glb toward the next joint, then draw hand, arrows and wire",
     ins=[("ARROWS", 6.5), ("WIRE", 9.0), ("POSE", 15.6)], outs=[("IMAGE", 11)])
node("disp", "source", 11, 42.8, 3.0, "Display", "", ins=[("IMAGE", 11)], h=1.3)

wire("pub", "JSON ~2 KB", "poll", "JSON")
wire("poll", "Q", "anim", "Q")
wire("poll", "FINGERS", "anim", "FINGERS")
wire("poll", "LM", "anim", "LM")
wire("poll", "MODE FADE", "prior", "MODE FADE", lane=19.0, o1=0.4, o2=0.45)
wire("anim", "FINGERSHOW", "gen", "B I v", o1=0.45)
wire("anim", "FINGERSHOW", "wire", "THUMB", o1=0.45)
wire("anim", "LM", "prior", "LM", lane=12.9, o1=0.3, o2=0.35)
wire("wire", "WIREDIR", "prior", "WIREDIR", o1=0.45)
wire("gen", "ARROWS", "rig", "ARROWS", lane=4.3, o1=0.4, o2=0.4)
wire("wire", "WIRE", "rig", "WIRE")
wire("prior", "POSE", "rig", "POSE")
wire("rig", "IMAGE", "disp", "IMAGE")

fig.savefig(OUT, dpi=80, facecolor="white")
print("wrote", os.path.normpath(OUT))
