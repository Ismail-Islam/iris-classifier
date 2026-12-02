import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from train import OUTPUTS, train


def test_accuracy_is_at_least_90_percent():
    assert train(test_size=0.2, random_state=42) >= 0.9


def test_confusion_matrix_is_saved():
    train(test_size=0.2, random_state=42)
    assert (OUTPUTS / "confusion_matrix.png").exists()
