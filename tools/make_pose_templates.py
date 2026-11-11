"""
Build the finger templates the viewer uses as pose priors (app/viewer.html).

While a state is shown, the 3D hand draws the fingers that state's rule defines
from a template instead of from MediaPipe's (often guessed) joints:
  Fleming   ring + pinky, curled
  Wire      index, middle, ring, pinky, curled round the wire

A template is BUILT from joint angles, not copied from MediaPipe's median
joints. MediaPipe flattens a curled finger's first bone (it points toward the
camera, where its depth guess is weakest): in the median grip the knuckles bend
only ~37 deg, so the fingers stuck out like a claw. Instead each finger bends by
FIST_ANGLES at knuckle, middle joint and tip joint, with bone lengths measured
on open-palm samples (fingers flat = measured best), starting from the class's
median knuckle positions, and the fingers are drawn together (CONVERGE) as in a
fist. The knuckles (MCP joints) are not templated: with the wrist they define
the palm frame, and they stay tracked.

The result is written between the `// <pose-templates>` markers in
app/viewer.html. Rerun after collecting more data.

Coordinates: the dataset stores normalized IMAGE landmarks (x right, y down,
z = MediaPipe depth, smaller = closer), with y in units of frame height. The
viewer receives (x, -y, z) in one unit. So y is flipped (the same flip
rotate.py's P matrix makes) and scaled by the frame's height / width.

Run: python tools/make_pose_templates.py [--aspect 0.75] [--dry-run]
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
from train_classifier import DEFAULT_CSV_PATH, FEATURE_COLUMNS  # noqa: E402

VIEWER = os.path.join(ROOT, "app", "viewer.html")
PALM_PAIRS = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 17))
TEMPLATED = {   # viewer state -> (class in the dataset, joints drawn from the template)
    1: ("fleming", (14, 15, 16, 18, 19, 20)),
    2: ("wire_grip", (6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20)),
}
CHAINS = {5: (6, 7, 8), 9: (10, 11, 12), 13: (14, 15, 16), 17: (18, 19, 20)}   # knuckle -> its finger
FIST_ANGLES = (85.0, 100.0, 65.0)   # flexion in degrees at knuckle, middle joint, tip joint
CONVERGE = {1: 0.3, 2: 0.5}         # how far curled fingers are drawn toward each other (0 = apart)
MIN_PALM_AREA = 0.25                # skip samples whose palm is seen edge-on (its frame is unreliable)


def to_viewer(X, aspect):
    V = X.reshape(-1, 21, 3).copy()
    V[:, :, 1] *= -aspect
    return V


def palm_basis(V):
    x = V[:, 5] - V[:, 17]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = V[:, 9] - V[:, 0]
    y -= (y * x).sum(1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    z = np.cross(x, y)
    scale = np.max([np.linalg.norm(V[:, a] - V[:, b], axis=1) for a, b in PALM_PAIRS], axis=0)
    return x, y, z, scale


def palm_area(V):
    p = V[:, [0, 1, 5, 9, 13, 17], :2]
    xs, ys = p[:, :, 0], p[:, :, 1]
    area = 0.5 * np.abs((xs * np.roll(ys, -1, axis=1)).sum(1) - (ys * np.roll(xs, -1, axis=1)).sum(1))
    span = np.max([np.linalg.norm(p[:, 0] - p[:, k], axis=1) for k in range(1, 6)], axis=0)
    return area / np.maximum(span, 1e-9) ** 2


def local_coords(V):
    """Joints in palm coordinates: x across the knuckles, y wrist -> middle knuckle, z palm side."""
    x, y, z, scale = palm_basis(V)
    rel = V - V[:, :1]
    local = np.stack([(rel * x[:, None]).sum(2), (rel * y[:, None]).sum(2), (rel * z[:, None]).sum(2)], axis=2)
    return local / scale[:, None, None]


def knuckle_bend(knuckle, nxt):
    """Degrees the first finger bone turns away from the palm's long axis."""
    u = nxt - knuckle
    return float(np.degrees(np.arccos(np.clip(u[1] / np.linalg.norm(u), -1.0, 1.0))))


def fist_finger(knuckle, lengths, lateral):
    """Joints of one curled finger in palm coordinates, bending toward the palm side (+z)."""
    joints, p, theta = [], np.array(knuckle, dtype=float), 0.0
    for flex, length in zip(FIST_ANGLES, lengths):
        theta += np.radians(flex)
        p = p + length * np.array([0.0, np.cos(theta), np.sin(theta)])
        joints.append(np.array([lateral, p[1], p[2]]))
    return joints


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data", default=DEFAULT_CSV_PATH)
    ap.add_argument("--aspect", type=float, default=0.75, help="frame height / width when collected (640x480)")
    ap.add_argument("--dry-run", action="store_true", help="print the templates, do not write the viewer")
    args = ap.parse_args()

    d = pd.read_csv(args.data)
    flat = to_viewer(d[d["label"] == "open_palm"][FEATURE_COLUMNS].values, args.aspect)
    flat = local_coords(flat[palm_area(flat) >= MIN_PALM_AREA])
    lengths = {k: [float(np.median(np.linalg.norm(flat[:, b] - flat[:, a], axis=1)))
                   for a, b in zip((k,) + ch, ch)] for k, ch in CHAINS.items()}

    lines = ["const POSE_TEMPLATES = {"]
    for state, (label, joints) in TEMPLATED.items():
        V = to_viewer(d[d["label"] == label][FEATURE_COLUMNS].values, args.aspect)
        V = V[palm_area(V) >= MIN_PALM_AREA]
        med = np.median(local_coords(V), axis=0)
        knuckles = [k for k, ch in CHAINS.items() if ch[0] in joints]
        centre = float(np.mean([med[k][0] for k in knuckles]))
        print(f"state {state} ({label}): knuckles from {len(V)} samples, bone lengths from {len(flat)} open palms")
        tpl = {}
        for k in knuckles:
            lateral = med[k][0] + CONVERGE[state] * (centre - med[k][0])
            tpl.update(dict(zip(CHAINS[k], fist_finger(med[k], lengths[k], lateral))))
            pip, tip = CHAINS[k][0], CHAINS[k][2]
            curl = np.linalg.norm(tpl[tip]) / np.linalg.norm(tpl[pip])
            print(f"  finger from knuckle {k:>2}: knuckle bend {knuckle_bend(med[k], tpl[pip]):3.0f} deg "
                  f"(MediaPipe median {knuckle_bend(med[k], med[pip]):3.0f}), tip-to-wrist / pip-to-wrist {curl:.2f}")
        body = ", ".join(f"{j}: [{tpl[j][0]:.3f}, {tpl[j][1]:.3f}, {tpl[j][2]:.3f}]" for j in joints)
        lines.append(f"  {state}: {{ {body} }},   // {label}: fist angles {FIST_ANGLES}, converge {CONVERGE[state]}")
    lines.append("};")
    block = "\n".join(lines)

    if args.dry_run:
        print(block)
        return
    html = open(VIEWER, encoding="utf-8").read()
    pattern = re.compile(r"(// <pose-templates>\n).*?(\n// </pose-templates>)", re.S)
    if not pattern.search(html):
        sys.exit("pose-templates markers not found in app/viewer.html")
    html = pattern.sub(lambda m: m.group(1) + block + m.group(2), html)
    open(VIEWER, "w", encoding="utf-8").write(html)
    print(f"wrote templates into {VIEWER}")


if __name__ == "__main__":
    main()
