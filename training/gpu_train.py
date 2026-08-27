"""Train a GPU transfer-learning classifier without changing the existing Keras model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from sklearn.metrics import f1_score

from app.predictor import DATASET, LABELS, ROOT

BATCH_SIZE = 16
WARMUP_EPOCHS = 3
FINE_TUNE_EPOCHS = 15
GPU_ARTIFACT = ROOT / "model" / "resnet50_dog_mood_final.pth"


def train():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	if device.type != "cuda":
		raise RuntimeError("CUDA is unavailable; refusing to run GPU training on CPU.")
	train_transform = transforms.Compose([
		transforms.Resize(256), transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
		transforms.RandomHorizontalFlip(), transforms.RandomRotation(8),
		transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.1),
		transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
	validation_transform = transforms.Compose([
		transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
		transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
	train_dataset = datasets.ImageFolder(DATASET, transform=train_transform)
	validation_dataset = datasets.ImageFolder(DATASET, transform=validation_transform)
	train_size = int(len(train_dataset) * 0.8)
	validation_size = len(train_dataset) - train_size
	train_set, train_indices = random_split(range(len(train_dataset)), [train_size, validation_size],
		generator=torch.Generator().manual_seed(7))
	validation_set = torch.utils.data.Subset(validation_dataset, train_indices.indices)
	train_set = torch.utils.data.Subset(train_dataset, train_set.indices)
	train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
		pin_memory=True)
	validation_loader = DataLoader(validation_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
		pin_memory=True)
	model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
	for parameter in model.parameters():
		parameter.requires_grad = False
	model.fc = nn.Sequential(nn.Dropout(0.45), nn.Linear(model.fc.in_features, len(LABELS)))
	model = model.to(device)
	optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
	scheduler = None
	criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
	best_accuracy = 0.0
	best_state = None
	for epoch in range(WARMUP_EPOCHS + FINE_TUNE_EPOCHS):
		model.train()
		for images, targets in train_loader:
			images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
			optimizer.zero_grad(set_to_none=True)
			loss = criterion(model(images), targets)
			loss.backward()
			optimizer.step()
		model.eval()
		correct = total = 0
		validation_predictions, validation_targets = [], []
		with torch.no_grad():
			for images, targets in validation_loader:
				output = model(images.to(device, non_blocking=True))
				predictions = output.argmax(1).cpu()
				correct += (predictions == targets).sum().item()
				total += len(targets)
				validation_predictions.extend(predictions.tolist())
				validation_targets.extend(targets.tolist())
		accuracy = correct / total
		macro_f1 = f1_score(validation_targets, validation_predictions, average="macro")
		print(f"epoch {epoch + 1}/{WARMUP_EPOCHS + FINE_TUNE_EPOCHS} validation_accuracy={accuracy:.4f} macro_f1={macro_f1:.4f}")
		if accuracy > best_accuracy:
			best_accuracy, best_state = accuracy, {key: value.cpu() for key, value in model.state_dict().items()}
		if epoch == WARMUP_EPOCHS - 1:
			for parameter in model.layer3.parameters():
				parameter.requires_grad = True
			for parameter in model.layer4.parameters():
				parameter.requires_grad = True
			optimizer = torch.optim.AdamW(filter(lambda parameter: parameter.requires_grad, model.parameters()),
				lr=8e-6, weight_decay=1e-4)
			scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2,
				factor=0.3)
		if epoch > 0 and scheduler is not None:
			scheduler.step(accuracy)
		model.train()
	model.load_state_dict(best_state)
	final_predictions, final_targets = [], []
	with torch.no_grad():
		for images, targets in validation_loader:
			final_predictions.extend(model(images.to(device, non_blocking=True)).argmax(1).cpu().tolist())
			final_targets.extend(targets.tolist())
	final_macro_f1 = f1_score(final_targets, final_predictions, average="macro")
	torch.save({"state_dict": model.state_dict(), "labels": LABELS,
				"accuracy": best_accuracy, "macro_f1": final_macro_f1,
				"architecture": "resnet50"}, GPU_ARTIFACT)
	print(f"GPU: {torch.cuda.get_device_name(0)}")
	print(f"Saved {GPU_ARTIFACT} with validation accuracy {best_accuracy:.4f} and macro F1 {final_macro_f1:.4f}")


if __name__ == "__main__":
	train()