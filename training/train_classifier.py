"""
Step 3: Train and compare landmark classifiers.

Loads a landmark dataset and compares three models -- SVM, Random Forest and a
small MLP -- on accuracy, per-class precision/recall, and single-sample
inference latency. The best model by held-out accuracy is saved for real-time
recognition to load.

Default paths (run from anywhere):
  data    training/data/pose_data.csv   (collected with training/collect_poses.py)
  model   app/models/pose_model.pkl     (what the live app loads)
  reports training/reports/             (comparison table + confusion matrices; git-ignored)

For the pose dataset a fourth row is added to the comparison: the RULE
BASELINE (hand_tracking.rule_pose_label), hand-written finger checks scored on
the same held-out rounds. It shows what training buys over plain rules.

IMPORTANT -- why the split is grouped by round:
    Samples are captured from a live video feed, so consecutive frames of the
    same held pose are near-duplicates. A random train/test split scatters
    those duplicates across both sides, letting the model "recall" test rows
    it effectively memorized from training, which inflates accuracy. Splitting
    by ROUND (one uninterrupted collection session at a given position /
    distance / angle) keeps every near-duplicate on one side, so the test
    score measures generalization to a NEW session -- which is what actually
    happens when someone uses the app.

    Expect a lower number here than a random split would report. That is the
    honest one.

Run: python training/train_classifier.py
"""

import argparse
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))   # hand_tracking.py: the same features the app uses

DEFAULT_CSV_PATH = os.path.join(ROOT, "training", "data", "pose_data.csv")
DEFAULT_MODEL_PATH = os.path.join(ROOT, "app", "models", "pose_model.pkl")
REPORT_DIR = os.path.join(ROOT, "training", "reports")

# The classifier input is exactly the 63 landmark features. Anything else in
# the CSV (label, round, collect_poses.py's diagnostic columns) is excluded.
FEATURE_COLUMNS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]

# Labels the rule baseline can produce; it only runs on datasets made of them.
POSE_LABELS = {"open_palm", "fleming", "wire_grip", "none"}

RANDOM_STATE = 42
LATENCY_REPEATS = 1000
TIE_MARGIN = 0.01   # held-out accuracy gap treated as a tie when picking the model to save


def build_models() -> dict:
    """
    The three candidates. SVM and MLP are wrapped in a StandardScaler --
    both are sensitive to feature magnitude, while the Random Forest is
    scale-invariant and takes the raw features.
    """
    return {
        "SVM (RBF)": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                random_state=RANDOM_STATE),
        ),
        # n_jobs=1 deliberately: the game predicts ONE sample per frame, and
        # at that batch size thread dispatch costs far more than the trees do
        # (n_jobs=-1 measured ~170ms/sample against a 33ms frame budget).
        # Even so, expect the forest to be the slowest of the three by an
        # order of magnitude -- per-tree call overhead doesn't amortize over
        # a single sample. That tradeoff is the point of measuring latency.
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
        ),
        "MLP (64,)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000,
                          random_state=RANDOM_STATE),
        ),
    }


def measure_latency(model, sample) -> float:
    """
    Mean wall-clock milliseconds for one predict_proba call on a single
    sample -- the shape the game actually calls it in, once per frame. A
    batched benchmark would understate it by amortizing per-call overhead.
    """
    batch = sample.reshape(1, -1)
    model.predict_proba(batch)  # warm up any lazy init so it isn't timed

    start = time.perf_counter()
    for _ in range(LATENCY_REPEATS):
        model.predict_proba(batch)
    elapsed = time.perf_counter() - start

    return (elapsed / LATENCY_REPEATS) * 1000.0


def load_dataset(csv_path):
    if not os.path.isfile(csv_path):
        sys.exit(f"{csv_path} not found. Collect data first.")
    data = pd.read_csv(csv_path)
    if data.empty:
        sys.exit(f"{csv_path} has no samples yet. Collect data first.")

    if "round" not in data.columns:
        sys.exit(
            f"{csv_path} has no 'round' column, so train/test cannot be split by\n"
            f"collection round and any accuracy it reported would be inflated by\n"
            f"near-duplicate frames. Recollect it."
        )

    missing = [c for c in FEATURE_COLUMNS if c not in data.columns]
    if missing:
        sys.exit(f"{csv_path} is missing feature columns: {missing[:5]}...")

    X = data[FEATURE_COLUMNS].values.astype(float)
    y = data["label"].values
    groups = data["round"].values

    return X, y, groups, data


class RuleBaseline:
    """Wraps hand_tracking.rule_pose_label so it can be scored like a model."""

    name = "Rule baseline"

    def __init__(self):
        from hand_tracking import rule_pose_label  # pose dataset only: pulls in mediapipe
        self._rule = rule_pose_label

    def predict(self, X):
        return np.array([self._rule(row) for row in X])


def report_rule_baseline(X_test, y_test, labels):
    """Score the rule baseline on the held-out rounds; returns a results row."""
    baseline = RuleBaseline()
    y_pred = baseline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    start = time.perf_counter()
    for _ in range(LATENCY_REPEATS):
        baseline.predict(X_test[:1])
    latency_ms = (time.perf_counter() - start) / LATENCY_REPEATS * 1000.0
    report = classification_report(y_test, y_pred, labels=labels, zero_division=0)
    print(f"--- {baseline.name} (no training) ---")
    print(f"Held-out accuracy: {accuracy:.4f}")
    print(f"Inference latency: {latency_ms:.3f} ms/sample")
    print(report)
    return {"name": baseline.name, "accuracy": accuracy, "cv_mean": float("nan"),
            "cv_std": float("nan"), "latency_ms": latency_ms, "report": report,
            "y_pred": y_pred}


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare landmark classifiers.")
    parser.add_argument("--data", default=DEFAULT_CSV_PATH, help="dataset CSV")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="where to save the best model")
    parser.add_argument("--features", choices=("auto", "raw", "shape"), default="auto",
                        help="raw = 63 landmark coordinates; shape = rotation-invariant hand-shape "
                             "features (hand_tracking.pose_shape_features). auto = shape for the pose "
                             "labels, raw for any other dataset")
    parser.add_argument("--report", default=None,
                        help="comparison table path (default: training/reports/model_comparison_<data>.txt)")
    args = parser.parse_args()
    stem = os.path.splitext(os.path.basename(args.data))[0]
    os.makedirs(REPORT_DIR, exist_ok=True)
    if args.report is None:
        args.report = os.path.join(REPORT_DIR, f"model_comparison_{stem}.txt")
    args.cm_prefix = os.path.join(REPORT_DIR, f"confusion_matrix_{stem}_")
    return args


def save_confusion_matrix(cm, labels, title, path):
    try:
        import matplotlib

        matplotlib.use("Agg")  # no interactive window; just write the file
        import matplotlib.pyplot as plt

        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(xticks_rotation=45)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
    except ImportError:
        pass  # matplotlib is optional; the console report stands


def main() -> None:
    args = parse_args()
    X_raw, y, groups, data = load_dataset(args.data)
    use_baseline = set(np.unique(y)) <= POSE_LABELS
    feature_set = args.features if args.features != "auto" else ("shape" if use_baseline else "raw")
    if feature_set == "shape":
        from hand_tracking import pose_shape_features  # pose dataset only: pulls in mediapipe
        X = pose_shape_features(X_raw)
    else:
        X = X_raw
    print(f"Features: {feature_set} ({X.shape[1]} per sample)")

    labels = sorted(data["label"].unique())
    n_rounds = len(np.unique(groups))

    print(f"Dataset: {len(data)} samples, {len(labels)} classes, {n_rounds} rounds")
    print(data["label"].value_counts().to_string())
    print()

    if n_rounds < 2:
        # Can't hold out a whole round, so no honest evaluation is possible.
        # Still produce a playable model rather than nothing, but say so loudly.
        print(
            "WARNING: only 1 collection round, so there is no held-out round to\n"
            "evaluate on. Skipping model comparison and fitting the SVM on all\n"
            "samples. Accuracy is UNKNOWN -- collect a second round (press `n`\n"
            "in the collector after moving / changing distance or angle)\n"
            "and retrain to get a real number.\n"
        )
        model = build_models()["SVM (RBF)"]
        model.fit(X, y)
        model.feature_set = feature_set   # pose_classifier.py applies the same transform
        joblib.dump(model, args.model)
        print(f"Saved SVM (RBF) (fit on all {len(X)} samples, unevaluated) to {args.model}")
        return

    # Held-out test set: whole rounds only, never split within a round.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    print(f"Train: {len(train_idx)} samples from rounds {sorted(np.unique(groups[train_idx]))}")
    print(f"Test:  {len(test_idx)} samples from rounds {sorted(np.unique(groups[test_idx]))}")
    print()

    # Cross-validation folds are also grouped, and capped by how many
    # distinct rounds the training portion actually has.
    n_cv_splits = min(5, len(np.unique(groups_train)))

    results = []
    for name, model in build_models().items():
        print(f"--- {name} ---")

        cv_scores = []
        if n_cv_splits >= 2:
            for cv_train, cv_val in GroupKFold(n_splits=n_cv_splits).split(
                X_train, y_train, groups_train
            ):
                fold_model = build_models()[name]
                fold_model.fit(X_train[cv_train], y_train[cv_train])
                cv_scores.append(
                    accuracy_score(y_train[cv_val], fold_model.predict(X_train[cv_val]))
                )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        latency_ms = measure_latency(model, X_test[0])

        print(f"Held-out accuracy: {test_accuracy:.4f}")
        if cv_scores:
            print(f"Grouped {n_cv_splits}-fold CV: "
                  f"{np.mean(cv_scores):.4f} +/- {np.std(cv_scores):.4f}")
        else:
            print("Grouped CV: skipped (not enough training rounds)")
        print(f"Inference latency: {latency_ms:.3f} ms/sample")
        print(classification_report(y_test, y_pred, labels=labels, zero_division=0))

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        slug = name.split()[0].lower()
        save_confusion_matrix(cm, labels, f"{name} Confusion Matrix", f"{args.cm_prefix}{slug}.png")

        results.append({
            "name": name,
            "model": model,
            "accuracy": test_accuracy,
            "cv_mean": float(np.mean(cv_scores)) if cv_scores else float("nan"),
            "cv_std": float(np.std(cv_scores)) if cv_scores else float("nan"),
            "latency_ms": latency_ms,
            "report": classification_report(y_test, y_pred, labels=labels, zero_division=0),
        })

    baseline = None
    if use_baseline:
        baseline = report_rule_baseline(X_raw[test_idx], y_test, labels)   # rules read raw landmarks
        cm = confusion_matrix(y_test, baseline["y_pred"], labels=labels)
        save_confusion_matrix(cm, labels, "Rule baseline Confusion Matrix", f"{args.cm_prefix}rules.png")

    # Comparison table, to console and to a file for the write-up.
    header = f"{'Model':<16}{'Test acc':>10}{'CV acc':>18}{'Latency':>12}"
    lines = [
        "Model comparison (train/test split grouped by collection round)",
        f"Dataset: {len(data)} samples, {len(labels)} classes, {n_rounds} rounds, features: {feature_set}",
        "",
        header,
        "-" * len(header),
    ]
    for r in results:
        cv_text = "n/a" if np.isnan(r["cv_mean"]) else f"{r['cv_mean']:.4f}+/-{r['cv_std']:.4f}"
        lines.append(
            f"{r['name']:<16}{r['accuracy']:>10.4f}{cv_text:>18}{r['latency_ms']:>10.3f}ms"
        )

    if baseline is not None:
        lines.append(
            f"{baseline['name']:<16}{baseline['accuracy']:>10.4f}{'n/a':>18}"
            f"{baseline['latency_ms']:>10.3f}ms   (no training)"
        )

    # Models within TIE_MARGIN of the best held-out accuracy are a tie (the gap is noise at
    # this many rounds); the tie goes to the fastest, since it runs on every video frame.
    top = max(r["accuracy"] for r in results)
    best = min((r for r in results if r["accuracy"] >= top - TIE_MARGIN), key=lambda r: r["latency_ms"])
    lines.extend(["", f"Saved: {best['name']} (best held-out accuracy; within {TIE_MARGIN:.0%} the fastest wins)", "",
                  f"--- {best['name']} per-class report ---", best["report"]])
    if baseline is not None:
        lines.extend([f"--- {baseline['name']} per-class report ---", baseline["report"]])

    table = "\n".join(lines)
    print()
    print(table)

    with open(args.report, "w") as f:
        f.write(table + "\n")

    # Refit the winner on every round before saving. The held-out score above
    # is the honest generalization estimate; the deployed model should still
    # learn from all collected data (including any class only present in the
    # test round).
    best["model"].fit(X, y)
    best["model"].feature_set = feature_set   # pose_classifier.py applies the same transform
    joblib.dump(best["model"], args.model)
    print(f"\nSaved {best['name']} (refit on all {len(X)} samples) to {args.model}")
    print(f"Comparison table written to {args.report}")


if __name__ == "__main__":
    main()
