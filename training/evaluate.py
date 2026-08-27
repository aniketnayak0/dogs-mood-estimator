"""Report precision, recall, F1, and accuracy on a held-out dataset slice."""
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.predictor import LABELS, _dataset_features, load_model


def evaluate():
	features, targets = _dataset_features()
	train_features, test_features, train_targets, test_targets = train_test_split(
		features, targets, test_size=0.2, stratify=targets, random_state=7)
	model, _ = load_model()
	model = clone(model).fit(train_features, train_targets)
	predictions = model.predict(test_features)
	print(f"Accuracy: {accuracy_score(test_targets, predictions):.3f}")
	print(classification_report(test_targets, predictions, labels=LABELS, zero_division=0))


if __name__ == "__main__":
	evaluate()
