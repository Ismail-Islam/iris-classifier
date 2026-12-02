"""Train a decision-tree classifier on the Iris dataset.

Usage:
    python src/train.py --test-size 0.2 --random-state 42

Prints the accuracy and saves the confusion-matrix figure and the trained model to outputs/.
"""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def train(test_size=0.2, random_state=42):
    """Run the whole workflow and return the accuracy on the test set."""
    # 1. Load the data: 150 flowers, 4 measurements each, 3 species
    iris = load_iris()
    X, y = iris.data, iris.target

    # 2. Split: the model learns from the training set and is marked on the test set it has never seen
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 3. Train the decision tree
    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    # 4. Predict on the test set
    y_pred = model.predict(X_test)

    # 5. Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.3f}")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # 6. Save the confusion matrix and the model
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.xlabel("Predicted species")
    plt.ylabel("Actual species")
    plt.title(f"Iris decision tree (accuracy {accuracy:.2f})")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "confusion_matrix.png", dpi=150)
    plt.close()
    joblib.dump(model, OUTPUTS / "model.joblib")
    print(f"Saved {OUTPUTS / 'confusion_matrix.png'} and {OUTPUTS / 'model.joblib'}")

    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Train a decision tree on the Iris dataset.")
    parser.add_argument("--test-size", type=float, default=0.2, help="share of data kept back for testing")
    parser.add_argument("--random-state", type=int, default=42, help="seed so results repeat exactly")
    args = parser.parse_args()
    train(args.test_size, args.random_state)


if __name__ == "__main__":
    main()
