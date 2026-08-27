from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2

from .predictor import MoodPredictor, TemporalRNN


def analyze_video(data: bytes, predictor: MoodPredictor, max_frames: int = 24) -> dict[str, Any]:
	with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
		handle.write(data)
		filename = handle.name
	capture = cv2.VideoCapture(filename)
	frame_results = []
	try:
		while len(frame_results) < max_frames:
			ok, frame = capture.read()
			if not ok:
				break
			frame_results.append(predictor.predict(frame))
	finally:
		capture.release()
		Path(filename).unlink(missing_ok=True)
	if not frame_results:
		raise ValueError("No readable frames were found in the video.")
	temporal = TemporalRNN().predict([item["probabilities"] for item in frame_results])
	mood = max(temporal, key=temporal.get)
	return {"mood": mood, "confidence": temporal[mood], "frames_analyzed": len(frame_results),
			"temporal_probabilities": temporal,
			"fuzzy": frame_results[-1]["fuzzy"]}
