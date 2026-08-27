# Dog Mood Vision Lab

Dog Mood Vision Lab is a FastAPI web app that estimates a dog's visible mood from an image or a short video. It returns one of five labels:

- `alert`
- `angry`
- `frown`
- `happy`
- `relax`

The result is an experimental computer-vision estimate, not a veterinary diagnosis. A prediction confidence describes the model's output for the uploaded media. The validation accuracy and macro F1 shown in the interface describe model performance on a held-out labeled dataset; they do not predict whether one uploaded file is correct.

## Features

- Image upload and drag-and-drop analysis
- Image URL analysis
- Video analysis using sampled frames and temporal smoothing
- Per-class probability bars
- Fuzzy mood interpretation and uncertainty estimate
- FastAPI health endpoint with model and validation metadata
- ResNet50 inference when the GPU checkpoint is present

## Project Layout

```text
app/           FastAPI application and inference code
static/        Browser UI
training/      Training and evaluation scripts
model/         Trained model checkpoint
dataset/       Local training images (not committed by default)
requirements.txt
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- About 4 GB of free disk space for Python packages and model downloads
- NVIDIA GPU with CUDA is recommended for training; CPU inference is supported
- A legally obtained, labeled dataset arranged as `dataset/<label>/*.jpg`

## Install

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run the commands from a terminal where the virtual environment is already activated, or use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Web App

From the repository root with the environment activated:

```powershell
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. The API health check is at <http://127.0.0.1:8000/api/health>.

The first run may download ImageNet weights if the fallback MobileNetV2 path is used. The included ResNet50 checkpoint is loaded when `model/resnet50_dog_mood_final.pth` is available.

## Train and Evaluate

The GPU training script expects the dataset folders listed above and CUDA:

```powershell
python training/gpu_train.py
```

The updated training script stores validation accuracy and macro F1 in the checkpoint. Restart the server after training so the new metrics appear in the UI.

The existing evaluation script evaluates the MobileNetV2 feature plus SVM pipeline:

```powershell
python training/evaluate.py
```

It prints accuracy, precision, recall, and F1 for a stratified held-out split.

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web interface |
| `GET` | `/api/health` | Model status and validation metadata |
| `POST` | `/api/predict` | Analyze an image file using `file` |
| `POST` | `/api/predict-url` | Analyze an image URL using `url` |
| `POST` | `/api/predict-video` | Analyze a video file using `file` |

## GitHub Upload

The dataset is ignored because it is large and its images may have usage restrictions. Only commit it if you have permission to redistribute every image. The model checkpoint is configured for Git LFS because GitHub warns about large binary files.

```powershell
git init
git lfs install
git add .
git status
git commit -m "Initial project upload"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your GitHub repository URL. Before committing, inspect `git status` and confirm that no secrets, virtual environments, caches, or private data are listed.

## Limitations

- Mood labels represent visual training categories and should not be treated as reliable statements about a dog's internal emotional state.
- A high prediction confidence is not the same as a high probability of correctness unless the model has been calibrated and independently validated.
- Video confidence is produced after temporal smoothing of sampled frame probabilities.
- The validation metrics depend on the dataset split and should be reported with the dataset source and class distribution.