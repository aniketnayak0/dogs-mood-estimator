# Dog Mood Vision Lab

Dog Mood Vision Lab is a computer-vision project for exploring visible dog mood patterns in photos and short videos. Upload media to receive a mood estimate, class probabilities, confidence, and a fuzzy interpretation of the result.

The model recognizes five visual categories:

- `alert`
- `angry`
- `frown`
- `happy`
- `relax`

This is an experimental research project, not a veterinary diagnostic tool. The labels describe learned visual patterns and should not be treated as a definitive statement about a dog's emotional state.

## What It Does

- Image upload and drag-and-drop analysis
- Image URL analysis
- Video analysis using sampled frames and temporal smoothing
- Per-class probability bars
- Fuzzy mood interpretation and uncertainty estimate
- FastAPI backend with a browser-based interface
- ResNet50 image classification with GPU support

For videos, the app samples individual frames and applies temporal smoothing to produce a more stable overall estimate.

## How To Read The Results

- **Confidence** is the model's score for the predicted mood in the uploaded image or video.
- **Accuracy** is the percentage of correct predictions on the validation set.
- **Macro F1** is the average F1 score across all five classes, giving each class equal importance.
- **Uncertainty** indicates how spread out the predicted class probabilities are.

Confidence and validation metrics measure different things: confidence belongs to one upload, while accuracy and F1 describe the model's general performance.

## Technology

Python, FastAPI, PyTorch, Torchvision, TensorFlow, OpenCV, scikit-learn, and vanilla JavaScript.

## Run Locally

Python 3.10 or newer is recommended. Install the dependencies from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

```powershell
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000> in a browser. The model status endpoint is available at <http://127.0.0.1:8000/api/health>.

The included ResNet50 checkpoint is loaded when `model/resnet50_dog_mood_final.pth` is available. CPU inference is supported; an NVIDIA GPU is recommended for training.

## Training And Evaluation

Training images should be organized as `dataset/<label>/*.jpg`. The dataset is not included in this repository. To train the ResNet50 model with CUDA:

```powershell
python training/gpu_train.py
```

The training script stores validation accuracy and macro F1 in the model checkpoint.

The existing evaluation script evaluates the MobileNetV2 feature plus SVM pipeline:

```powershell
python training/evaluate.py
```

The evaluation script prints accuracy, precision, recall, and F1 for a stratified held-out split.

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web interface |
| `GET` | `/api/health` | Model status and validation metadata |
| `POST` | `/api/predict` | Analyze an image file using `file` |
| `POST` | `/api/predict-url` | Analyze an image URL using `url` |
| `POST` | `/api/predict-video` | Analyze a video file using `file` |

## Limitations

- A high prediction confidence is not necessarily a high probability of correctness because the model has not been fully calibrated.
- Results depend on lighting, pose, image quality, breed, and how closely the upload resembles the training data.
- The validation metrics depend on the dataset source, class distribution, and selected split.