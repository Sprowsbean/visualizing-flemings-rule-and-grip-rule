"""
Replay your RECORDED takes through the classifier and both trigger modes, and
show where it makes mistakes.

Unlike simulate_trigger_modes.py (scripted noise), this uses real landmark
rows from pose_data.csv. Each take is classified by a model trained on every
OTHER take (leave-one-take-out), so a take is never judged by a model that has
already seen it -- the mistakes shown are the ones a fresh session would hit.

A take = one uninterrupted recording (up to 60 rows at 10 Hz). Rows are
replayed at 30 fps (each row held for 3 frames) through StateLock, starting
from Idle, in both "hold" and "toggle" mode.

Run: python tools/replay_recorded_takes.py [--data path/to/pose_data.csv]
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "training"))

import numpy as np
import pandas as pd

from hand_tracking import FEATURE_SETS, apply_entry_gate  # noqa: E402
from state_lock import LABEL_STATE, STATE_LABEL, STATE_NAMES, StateLock  # noqa: E402
from train_classifier import DEFAULT_CSV_PATH, FEATURE_COLUMNS, build_models  # noqa: E402

TAKE_ROWS = 60          # collect_poses.SAMPLES_PER_TAKE
REPEAT = 3              # 10 Hz recording -> 30 fps replay
DT = 1 / 30


def split_takes(data):
    """Consecutive rows with the same label and round, cut into <=60-row takes."""
    run_id = ((data["label"] != data["label"].shift()) | (data["round"] != data["round"].shift())).cumsum()
    takes = []
    for _, run in data.groupby(run_id, sort=False):
        for start in range(0, len(run), TAKE_ROWS):
            takes.append(run.iloc[start:start + TAKE_ROWS])
    return takes


def replay(probs_rows, raw_rows, mode):
    """Feed one take through a fresh StateLock, as the live app does (entry gate included);
    return the state shown per frame."""
    lock = StateLock(mode)
    states, t = [], 0.0
    for probs, raw in zip(probs_rows, raw_rows):
        for _ in range(REPEAT):
            gated = apply_entry_gate(probs, raw, holding=STATE_LABEL.get(lock.state))
            states.append(lock.update(gated, t))
            t += DT
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--data", default=DEFAULT_CSV_PATH)
    parser.add_argument("--features", choices=tuple(FEATURE_SETS), default="shape",
                        help="feature set, as in train_classifier.py (pose models use shape)")
    args = parser.parse_args()
    feats = FEATURE_SETS[args.features]

    data = pd.read_csv(args.data)
    takes = split_takes(data)
    print(f"{len(data)} rows, {len(takes)} takes, {data['round'].nunique()} round(s)")
    print("Each take is classified by a model trained on all OTHER takes.\n")

    results = []
    take_no = {label: 0 for label in LABEL_STATE.keys() | {"none"}}
    for k, take in enumerate(takes):
        rest = pd.concat([t for j, t in enumerate(takes) if j != k])
        model = build_models()["SVM (RBF)"]
        model.fit(feats(rest[FEATURE_COLUMNS].values), rest["label"].values)
        proba = model.predict_proba(feats(take[FEATURE_COLUMNS].values))
        probs_rows = [dict(zip(model.classes_, p)) for p in proba]
        top = [max(p, key=p.get) for p in probs_rows]

        label = take["label"].iloc[0]
        take_no[label] += 1
        want = LABEL_STATE.get(label, 0)          # none -> should stay Idle
        row = {"take": f"{label} #{take_no[label]}", "round": int(take["round"].iloc[0]),
               "rows": len(take), "label": label,
               "frame_acc": float(np.mean([t == label for t in top]))}
        wrong = pd.Series([t for t in top if t != label])
        row["mistaken_for"] = (f"{wrong.value_counts().index[0]} ({len(wrong)})" if len(wrong) else "-")

        for mode in ("hold", "toggle"):
            states = replay(probs_rows, take[FEATURE_COLUMNS].values, mode)
            if want == 0:
                # none / open_palm take: any time in state 1 or 2 is a mistake
                bad = [s for s in states if s != 0]
                row[f"{mode}_result"] = (f"WRONG: showed {STATE_NAMES[pd.Series(bad).mode()[0]]} "
                                         f"{len(bad) * DT:.1f}s" if bad else "ok (stayed Idle)")
            else:
                first = next((i for i, s in enumerate(states) if s == want), None)
                if first is None:
                    row[f"{mode}_result"] = f"MISSED: never showed {STATE_NAMES[want]}"
                else:
                    after = states[first:]
                    drops = sum(1 for a, b in zip(after, after[1:]) if a == want and b != want)
                    off = sum(1 for s in after if s != want) / len(after)
                    row[f"{mode}_result"] = (f"in {first * DT:.2f}s, {drops} drop(s), "
                                             f"{off:.0%} off" + ("  <-- " if drops or off > 0.1 else ""))
        results.append(row)

    df = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print(df[["take", "round", "rows", "frame_acc", "mistaken_for", "hold_result", "toggle_result"]]
          .to_string(index=False, formatters={"frame_acc": "{:.0%}".format}))

    print("\nPer class (frames classified correctly, takes with a mistake in hold mode):")
    for label, g in df.groupby("label"):
        bad = g["hold_result"].str.contains("WRONG|MISSED|<--").sum()
        print(f"  {label:<10} {g['frame_acc'].mean():.0%} frames correct, "
              f"{bad}/{len(g)} takes with a mistake")
    print("\nframe_acc = per-frame classifier accuracy on that take; "
          "'<--' marks drop-outs or >10% time in the wrong state.")


if __name__ == "__main__":
    main()
