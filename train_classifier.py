"""
Step 3: Train the gesture classifier.

Loads the 63-feature landmark dataset collected by collect_gestures.py,
trains an SVM to distinguish "gun_pose" from "thumb_down", and reports
accuracy + a confusion matrix on a held-out test split. The trained
model is saved for Step 4's real-time recognition to load.

Run: python train_classifier.py
"""

import joblib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

CSV_PATH = "gesture_data.csv"
MODEL_PATH = "gesture_model.pkl"


def main() -> None:
    data = pd.read_csv(CSV_PATH)

    feature_columns = [c for c in data.columns if c != "label"]
    X = data[feature_columns].values
    y = data["label"].values

    # Stratify so both classes are proportionally represented in the
    # test split, even with a modest dataset size.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # RBF kernel: a strong default for small, low-dimensional datasets
    # like this 63-feature landmark vector.
    model = SVC(kernel="rbf", C=10, gamma="scale", probability=True)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    labels = sorted(data["label"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Classes: {labels}")
    print("Confusion matrix (rows=true, cols=predicted):")
    print(cm)

    try:
        import matplotlib.pyplot as plt

        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot()
        plt.title("Gesture Classifier Confusion Matrix")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        print("Confusion matrix plot saved to confusion_matrix.png")
    except ImportError:
        pass  # matplotlib is optional; console output above is sufficient

    joblib.dump(model, MODEL_PATH)
    print(f"Trained model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
