"""Fine-tune MobileNetV2 directly for the five dog mood classes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from app.predictor import DATASET, FINETUNED_ARTIFACT, LABELS, IMAGE_SIZE

BATCH_SIZE = 32


def train():
	train_data = keras.utils.image_dataset_from_directory(
		DATASET, labels="inferred", label_mode="categorical", class_names=LABELS,
		image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, validation_split=0.2,
		subset="training", seed=7)
	validation_data = keras.utils.image_dataset_from_directory(
		DATASET, labels="inferred", label_mode="categorical", class_names=LABELS,
		image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, validation_split=0.2,
		subset="validation", seed=7)
	augment = keras.Sequential([
		layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
		layers.RandomZoom(0.15), layers.RandomContrast(0.1)])
	backbone = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3))
	backbone.trainable = False
	inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
	x = augment(inputs)
	x = layers.Lambda(preprocess_input)(x)
	x = backbone(x, training=False)
	x = layers.GlobalAveragePooling2D()(x)
	x = layers.Dropout(0.35)(x)
	outputs = layers.Dense(len(LABELS), activation="softmax")(x)
	model = keras.Model(inputs, outputs)
	model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
	model.fit(train_data, validation_data=validation_data, epochs=3,
		callbacks=[keras.callbacks.EarlyStopping(patience=1, restore_best_weights=True)])
	backbone.trainable = True
	for layer in backbone.layers[:-30]:
		layer.trainable = False
	model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
	model.fit(train_data, validation_data=validation_data, epochs=5,
		callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
	model.save(FINETUNED_ARTIFACT)
	print(f"Saved fine-tuned model to {FINETUNED_ARTIFACT}")


if __name__ == "__main__":
	train()