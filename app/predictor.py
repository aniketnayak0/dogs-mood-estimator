from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import torch
from torchvision import models, transforms
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model as load_keras_model
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
ARTIFACT = ROOT / "model" / "mobilenet_svm_dog_mood.joblib"
FINETUNED_ARTIFACT = ROOT / "model" / "finetuned_dog_mood.keras"
GPU_ARTIFACT = ROOT / "model" / "resnet50_dog_mood_final.pth"
LABELS = ["alert", "angry", "frown", "happy", "relax"]
IMAGE_SIZE = (224, 224)
_EMBEDDER = None


def _get_embedder():
	global _EMBEDDER
	if _EMBEDDER is None:
		_EMBEDDER = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
	return _EMBEDDER


def extract_features(image: np.ndarray) -> np.ndarray:
	"""Extract a 1280-value ImageNet transfer-learning embedding."""
	return extract_features_batch([image])[0]


def extract_features_batch(images: list[np.ndarray]) -> np.ndarray:
	"""Extract embeddings in batches so CPU inference remains practical."""
	if not images or any(image is None or image.size == 0 for image in images):
		raise ValueError("One of the images could not be decoded.")
	resized = [cv2.resize(image, IMAGE_SIZE) for image in images]
	rgb = np.asarray([cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in resized], dtype=np.float32)
	batch = preprocess_input(rgb)
	return _get_embedder()(batch, training=False).numpy().astype(np.float32)


def _dataset_features():
	images, targets = [], []
	for label in LABELS:
		for path in sorted((DATASET / label).glob("*")):
			image = cv2.imread(str(path))
			if image is not None:
				images.append(image)
				targets.append(label)
	features = []
	for start in range(0, len(images), 64):
		features.extend(extract_features_batch(images[start:start + 64]))
	return np.asarray(features), targets


def _train_model() -> tuple[Any, dict[str, Any]]:
	features, targets = _dataset_features()
	if not len(features):
		raise FileNotFoundError("No readable images were found under dataset/.")
	model = make_pipeline(StandardScaler(), SVC(C=4, kernel="rbf", probability=True,
														 class_weight="balanced", random_state=7))
	model.fit(features, targets)
	metadata = {"labels": LABELS, "samples": len(targets), "feature_size": len(features[0]),
				"backbone": "MobileNetV2 ImageNet"}
	ARTIFACT.parent.mkdir(exist_ok=True)
	joblib.dump({"model": model, "metadata": metadata}, ARTIFACT)
	return model, metadata


def _legacy_extract_features(image: np.ndarray) -> np.ndarray:
	"""Compatibility implementation kept below the batched path."""
	if image is None or image.size == 0:
		raise ValueError("The uploaded image could not be decoded.")
	resized = cv2.resize(image, IMAGE_SIZE)
	rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
	batch = preprocess_input(np.expand_dims(rgb, axis=0))
	return _get_embedder()(batch, training=False).numpy()[0].astype(np.float32)


def load_model() -> tuple[Any, dict[str, Any]]:
	if ARTIFACT.exists():
		saved = joblib.load(ARTIFACT)
		return saved["model"], saved["metadata"]
	return _train_model()


def fuzzy_interpretation(probabilities: dict[str, float]) -> dict[str, Any]:
	"""Apply transparent fuzzy memberships instead of treating SVM scores as certainty."""
	happy = probabilities.get("happy", 0.0)
	calm = probabilities.get("relax", 0.0)
	tense = max(probabilities.get("angry", 0.0), probabilities.get("frown", 0.0))
	uncertainty = 1.0 - max(probabilities.values())
	if tense > 0.45:
		interpretation = "possibly stressed"
	elif happy > 0.38:
		interpretation = "positive and engaged"
	elif calm > 0.38:
		interpretation = "calm and comfortable"
	else:
		interpretation = "mixed signals"
	return {"interpretation": interpretation,
			"memberships": {"positive": round(happy, 3), "calm": round(calm, 3),
							"tense": round(tense, 3)},
			"uncertainty": round(float(uncertainty), 3)}


class TemporalRNN:
	"""Small recurrent temporal smoother for frame-level mood probabilities."""
	def __init__(self, momentum: float = 0.72):
		self.momentum = momentum
		self.hidden: np.ndarray | None = None

	def predict(self, sequence: list[dict[str, float]]) -> dict[str, float]:
		if not sequence:
			return {}
		state = np.zeros(len(LABELS), dtype=np.float32)
		for item in sequence:
			current = np.array([item.get(label, 0.0) for label in LABELS], dtype=np.float32)
			state = self.momentum * state + (1 - self.momentum) * current
		state /= state.sum() or 1
		return {label: round(float(value), 4) for label, value in zip(LABELS, state)}


class MoodPredictor:
	def __init__(self):
		self.gpu_model = None
		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
		if GPU_ARTIFACT.exists():
			self.gpu_model = models.resnet50(weights=None)
			self.gpu_model.fc = torch.nn.Sequential(torch.nn.Dropout(0.45),
													 torch.nn.Linear(self.gpu_model.fc.in_features, len(LABELS)))
			checkpoint = torch.load(GPU_ARTIFACT, map_location=self.device, weights_only=True)
			self.gpu_model.load_state_dict(checkpoint["state_dict"])
			self.gpu_model.to(self.device).eval()
			self.metadata = {"backbone": "ResNet50 GPU", "accuracy": checkpoint.get("accuracy", 0.0),
							"macro_f1": checkpoint.get("macro_f1"),
							"samples": 9325, "device": str(self.device)}
		else:
			self.deep_model = load_keras_model(FINETUNED_ARTIFACT) if FINETUNED_ARTIFACT.exists() else None
			self.model, self.metadata = load_model() if self.deep_model is None else (None, {"backbone": "fine-tuned MobileNetV2"})
		self.transform = transforms.Compose([
			transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
			transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

	def predict(self, image: np.ndarray) -> dict[str, Any]:
		if self.gpu_model is not None:
			rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
			flipped = cv2.flip(rgb, 1)
			with torch.inference_mode():
				inputs = torch.stack([self.transform(rgb), self.transform(flipped)]).to(self.device)
				logits = self.gpu_model(inputs)
				probabilities_array = torch.softmax(logits, dim=1).mean(dim=0).cpu().numpy()
			probabilities = {label: round(float(value), 4)
							 for label, value in zip(LABELS, probabilities_array)}
			label = max(probabilities, key=probabilities.get)
			return {"mood": label, "confidence": probabilities[label],
					"probabilities": probabilities, "fuzzy": fuzzy_interpretation(probabilities)}
		if self.deep_model is not None:
			resized = cv2.cvtColor(cv2.resize(image, IMAGE_SIZE), cv2.COLOR_BGR2RGB)
			probabilities_array = self.deep_model.predict(np.expand_dims(resized, 0), verbose=0)[0]
			probabilities = {label: round(float(value), 4)
							 for label, value in zip(LABELS, probabilities_array)}
			label = max(probabilities, key=probabilities.get)
			return {"mood": label, "confidence": probabilities[label],
					"probabilities": probabilities, "fuzzy": fuzzy_interpretation(probabilities)}
		features = extract_features(image).reshape(1, -1)
		probabilities_array = self.model.predict_proba(features)[0]
		classes = self.model.classes_
		probabilities = {str(label): round(float(value), 4)
						 for label, value in zip(classes, probabilities_array)}
		label = max(probabilities, key=probabilities.get)
		return {"mood": label, "confidence": probabilities[label],
				"probabilities": probabilities, "fuzzy": fuzzy_interpretation(probabilities)}


def decode_image(data: bytes) -> np.ndarray:
	image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
	if image is None:
		raise ValueError("Unsupported or corrupted image.")
	return image
