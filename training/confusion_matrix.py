"""Create confusion_matrix.png and tsne_features.csv for model inspection."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.predictor import LABELS, _dataset_features, load_model


def create_reports():
	features, targets = _dataset_features()
	train_features, test_features, train_targets, test_targets = train_test_split(
		features, targets, test_size=0.2, stratify=targets, random_state=7)
	model, _ = load_model()
	model = clone(model).fit(train_features, train_targets)
	predicted = model.predict(test_features)
	matrix = confusion_matrix(test_targets, predicted, labels=LABELS)
	ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(cmap="Blues", xticks_rotation=35)
	plt.tight_layout()
	plt.savefig(Path(__file__).with_name("confusion_matrix.png"), dpi=160)
	embeddings = TSNE(n_components=2, random_state=7, init="pca").fit_transform(np.asarray(train_features))
	with open(Path(__file__).with_name("tsne_features.csv"), "w", newline="") as file:
		writer = csv.writer(file)
		writer.writerow(["x", "y", "mood"])
		writer.writerows(zip(embeddings[:, 0], embeddings[:, 1], train_targets))
	print("Saved confusion_matrix.png and tsne_features.csv")


if __name__ == "__main__":
	create_reports()
