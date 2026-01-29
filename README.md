# Agri-Vision: Cotton Crop Maturity & Health Classifier

A specialized Computer Vision system for analyzing cotton crops to determine growth phase and health status.

## Features

- **Multi-Stage Classification**: Categorizes cotton into 4 growth phases
- **Health Assessment**: Detects anomalies and provides health scores
- **Grad-CAM Visualization**: Shows model attention areas
- **REST API**: JSON-based inference pipeline
- **Web Interface**: Upload and analyze cotton crop images

## Project Structure

```
agri-vision/
├── backend/
│   ├── model/
│   │   ├── train.py
│   │   ├── model.py
│   │   └── data_augmentation.py
│   ├── api.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── README.md
```

## Setup

1. Install dependencies: `pip install -r backend/requirements.txt`
2. Train model: `python backend/model/train.py`
3. Start API: `python backend/api.py`
4. Open `frontend/index.html` in browser

## API Usage

```bash
curl -X POST -F "image=@cotton.jpg" http://localhost:5000/analyze
```

Response:
```json
{
  "stage": "Phase 3",
  "is_ripped": true,
  "health_score": 85,
  "gradcam_image": "base64_encoded_heatmap"
}
```
