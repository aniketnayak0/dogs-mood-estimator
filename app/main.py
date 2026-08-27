from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .predictor import MoodPredictor, decode_image
from .video_processor import analyze_video

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Dog Mood Vision Lab")
predictor = MoodPredictor()
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def home():
	return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
	return {"status": "ready", "model": predictor.metadata.get("backbone", "unknown"),
				"accuracy": predictor.metadata.get("accuracy", 0.0),
				"macro_f1": predictor.metadata.get("macro_f1"),
				"device": predictor.metadata.get("device", "cpu"),
				"samples": predictor.metadata.get("samples", 0)}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
	try:
		return predictor.predict(decode_image(await file.read()))
	except (ValueError, FileNotFoundError) as error:
		raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/predict-url")
async def predict_url(url: str = Form(...)):
	parsed = urlparse(url)
	if parsed.scheme not in {"http", "https"} or not parsed.netloc:
		raise HTTPException(status_code=400, detail="Enter a valid http or https image URL.")
	try:
		request = Request(url, headers={"User-Agent": "DogMoodVisionLab/1.0"})
		with urlopen(request, timeout=12) as response:
			if not response.headers.get("Content-Type", "").startswith("image/"):
				raise ValueError("The URL does not point to an image.")
			data = response.read(12 * 1024 * 1024 + 1)
		if len(data) > 12 * 1024 * 1024:
			raise ValueError("The image is larger than 12 MB.")
		return predictor.predict(decode_image(data))
	except HTTPException:
		raise
	except Exception as error:
		raise HTTPException(status_code=400, detail=f"Could not read image URL: {error}") from error


@app.post("/api/predict-video")
async def predict_video(file: UploadFile = File(...)):
	try:
		return analyze_video(await file.read(), predictor)
	except ValueError as error:
		raise HTTPException(status_code=400, detail=str(error)) from error
