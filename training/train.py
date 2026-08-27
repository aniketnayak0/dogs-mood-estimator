"""Train the feature-based SVM used by the API."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.predictor import _train_model


if __name__ == "__main__":
	model, metadata = _train_model()
	print(f"Saved SVM with {metadata['samples']} samples and {metadata['feature_size']} features")
