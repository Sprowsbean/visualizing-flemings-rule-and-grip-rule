"""
Hold vs toggle: play the same scripted, noisy classifier output through both
StateLock modes and measure what a user would feel.

This is a simulation, not a live test: the per-frame classifier probabilities
are synthetic. The noise model is deliberately pessimistic -- bursts where the
held pose is misread (as happens when a finger turns edge-on or hides behind
the hand), mixed frames while moving between poses, and near-miss poses that
partly look like a real one. Rerun it on real recordings once pose_model.pkl
exists to confirm the numbers.

Run: python tools/simulate_trigger_modes.py
"""

import random
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from state_lock import LABEL_STATE, StateLock  # noqa: E402

FPS = 30
DT = 1 / FPS
TRIALS = 300
SEED = 7

LABELS = ["open_palm", "fleming", "wire_grip", "none"]

# Misread bursts while a pose is genuinely held.
BURST_START_PROB = 0.03      # chance per frame that a misread burst starts (~1/s)
BURST_FRAMES = (3, 12)       # 0.1 - 0.4 s
HIDDEN_IN_BURST = 0.5        # Fleming bursts where the tracker flags one finger hidden


def _normalise(p):
    total = sum(p.values())
    return {k: v / total for k, v in p.items()}


def held(label, rng, in_burst):
    label = label.replace("_hard", "")
    """Probabilities for a frame where `label` is really being held."""
    if not in_burst:
        p = {k: rng.uniform(0.0, 0.08) for k in LABELS}
        p[label] = rng.uniform(0.75, 0.97)
        return _normalise(p)
    # Misread: the true class drops low, mostly into none, sometimes into a
    # neighbouring class -- but not confidently (stays under ENTER_CONF).
    p = {k: rng.uniform(0.0, 0.05) for k in LABELS}
    p[label] = rng.uniform(0.05, 0.35)
    wrong = rng.choice([k for k in LABELS if k != label and k != "open_palm"])
    p[wrong] = rng.uniform(0.3, 0.6)
    return _normalise(p)


def relaxed(rng):
    p = {k: rng.uniform(0.0, 0.12) for k in LABELS}
    p["none"] = rng.uniform(0.7, 0.95)
    return _normalise(p)


def near_miss_tucked_fist(rng):
    """Fist with the thumb tucked: 'none', but looks partly like wire_grip."""
    p = {k: rng.uniform(0.0, 0.05) for k in LABELS}
    p["none"] = rng.uniform(0.55, 0.8)
    p["wire_grip"] = rng.uniform(0.15, 0.4)
    return _normalise(p)


def moving(rng):
    p = {k: rng.uniform(0.05, 0.45) for k in LABELS}
    return _normalise(p)


# A scenario is a list of segments: (kind, seconds). kind is a label being
# held, "relax", "tucked", "move", "flash:<label>", or "lost".
SCENARIOS = {
    "Explore Fleming 6 s, relax": [
        ("open_palm", 1.0), ("move", 0.3), ("fleming", 6.0), ("move", 0.3), ("relax", 3.0)],
    "Accidental 0.2 s Fleming flash": [
        ("relax", 1.0), ("flash:fleming", 0.2), ("relax", 3.0)],
    "Fleming -> wire -> relax": [
        ("relax", 0.5), ("fleming", 3.0), ("move", 0.3), ("wire_grip", 3.0), ("move", 0.3),
        ("relax", 3.0)],
    "Fleming, long 0.5-0.8 s misreads": [
        ("relax", 0.5), ("fleming_hard", 8.0), ("relax", 2.0)],
    "Fleming, exit with open palm": [
        ("relax", 0.5), ("fleming", 3.0), ("move", 0.2), ("exit_palm", 2.0)],
    "Hand leaves frame 0.3 s mid-hold": [
        ("fleming", 2.0), ("lost", 0.3), ("fleming", 2.0), ("lost", 3.0)],
    "Wire then thumb-tucked fist": [
        ("wire_grip", 3.0), ("move", 0.2), ("tucked", 3.0)],
}


def frames_for(scenario, rng):
    """Yield (probs, hidden, intended_state, is_held_segment, segment_index)."""
    for idx, (kind, seconds) in enumerate(scenario):
        n = int(round(seconds * FPS))
        burst_left = 0
        for _ in range(n):
            hidden = [False, False, False]
            if kind == "exit_palm":
                yield held("open_palm", rng, False), hidden, 0, False, idx
            elif kind in LABEL_STATE or kind == "fleming_hard":
                hard = kind == "fleming_hard"
                if burst_left == 0 and rng.random() < (0.02 if hard else BURST_START_PROB):
                    burst_left = rng.randint(*((15, 24) if hard else BURST_FRAMES))
                in_burst = burst_left > 0
                burst_left = max(burst_left - 1, 0)
                probs = held(kind, rng, in_burst)
                if in_burst and kind.startswith("fleming") and rng.random() < HIDDEN_IN_BURST:
                    hidden[rng.randrange(3)] = True
                yield probs, hidden, LABEL_STATE[kind.replace("_hard", "")], True, idx
            elif kind.startswith("flash:"):
                yield held(kind.split(":")[1], rng, False), hidden, 0, False, idx
            elif kind == "relax":
                yield relaxed(rng), hidden, 0, False, idx
            elif kind == "tucked":
                yield near_miss_tucked_fist(rng), [True, True, False], 0, False, idx
            elif kind == "move":
                yield moving(rng), hidden, None, False, idx
            elif kind == "lost":
                yield None, hidden, None, False, idx


def run(mode, scenario, rng):
    lock = StateLock(mode)
    t = 0.0
    m = {"drops": 0, "held_frames": 0, "wrong_while_held": 0,
         "linger_s": 0.0, "false_entries": 0, "latencies": []}
    seg_start_state, prev_state, prev_seg, reached = None, 0, -1, False
    seg_frame = 0
    for probs, hidden, intended, is_held, seg in frames_for(scenario, rng):
        if seg != prev_seg:
            prev_seg, seg_frame, reached = seg, 0, False
        state = lock.update(probs, t, hidden)
        t += DT
        seg_frame += 1

        if is_held:
            m["held_frames"] += 1
            if state == intended and not reached:
                reached = True
                if intended != 0:          # idle is "reached" instantly; not an entry
                    m["latencies"].append(seg_frame * DT * 1000)
            if reached and state != intended:
                m["wrong_while_held"] += 1
            if reached and prev_state == intended and state != intended:
                m["drops"] += 1
        elif intended == 0 and state != 0:
            m["linger_s"] += DT
        if state != prev_state and state != 0 and not is_held:
            m["false_entries"] += 1
        prev_state = state
    return m


def main():
    print(__doc__.strip().splitlines()[0])
    print(f"{TRIALS} trials per scenario, 30 fps, misread burst ~1/s lasting 0.1-0.4 s\n")
    header = (f"{'Scenario':<34}{'Mode':<8}{'Entry ms':>9}{'Drops':>8}"
              f"{'Wrong %':>9}{'False in':>9}{'Linger s':>10}")
    print(header)
    print("-" * len(header))
    totals = {"hold": {}, "toggle": {}}
    for name, scenario in SCENARIOS.items():
        for mode in ("hold", "toggle"):
            rng = random.Random(SEED)          # same noise for both modes
            agg = {"drops": 0, "held_frames": 0, "wrong_while_held": 0,
                   "linger_s": 0.0, "false_entries": 0, "latencies": []}
            for _ in range(TRIALS):
                r = run(mode, scenario, rng)
                for k in agg:
                    agg[k] += r[k]
            lat = (sum(agg["latencies"]) / len(agg["latencies"])) if agg["latencies"] else float("nan")
            wrong = 100 * agg["wrong_while_held"] / max(agg["held_frames"], 1)
            row = {
                "entry": lat,
                "drops": agg["drops"] / TRIALS,
                "wrong": wrong,
                "false": agg["false_entries"] / TRIALS,
                "linger": agg["linger_s"] / TRIALS,
            }
            for k, v in row.items():
                totals[mode].setdefault(k, []).append(v)
            print(f"{name:<34}{mode:<8}{row['entry']:>9.0f}{row['drops']:>8.2f}"
                  f"{row['wrong']:>8.1f}%{row['false']:>9.2f}{row['linger']:>10.2f}")
        print()

    print("Columns (per run of the scenario, averaged):")
    print("  Entry ms  time from starting a pose to its state appearing")
    print("  Drops     times the state fell out while the pose was still held")
    print("  Wrong %   share of held frames showing the wrong state (after first reaching it)")
    print("  False in  switches INTO 1/2 while no pose was deliberately held")
    print("  Linger s  seconds a 1/2 state stayed on screen after the user stopped posing")


if __name__ == "__main__":
    main()
