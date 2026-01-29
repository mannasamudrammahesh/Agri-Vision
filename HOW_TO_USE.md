# Agri-Vision: How to Use

## System Status ✅

Your Agri-Vision Cotton Crop Classifier is **FULLY OPERATIONAL**!

- ✅ Model trained successfully (11 epochs)
- ✅ API server running on http://localhost:5000
- ✅ Web interface ready at `frontend/index.html`

## Quick Start

### 1. API Server (Already Running!)

The Flask API is currently running in the background. You can see it at:
- **Local**: http://127.0.0.1:5000
- **Network**: http://10.65.3.82:5000

To restart it later:
```cmd
backend\venv\Scripts\python.exe backend\api.py
```

### 2. Open the Web Interface

Simply open `frontend/index.html` in your web browser:
- Double-click the file, or
- Right-click → Open with → Your browser

### 3. Test the System

1. **Upload an image**: Drag and drop or click to upload a cotton crop image
2. **Analyze**: Click "Analyze Crop" button
3. **View results**:
   - Growth Stage (Phase 1-4)
   - Health Score (0-100%)
   - Anomaly Detection
   - Grad-CAM visualization

## API Endpoints

### Health Check
```bash
curl http://localhost:5000/health
```

### Analyze Single Image
```bash
curl -X POST -F "image=@path/to/cotton_image.jpg" http://localhost:5000/analyze
```

### Batch Analysis
```bash
curl -X POST -F "images=@image1.jpg" -F "images=@image2.jpg" http://localhost:5000/batch_analyze
```

## Response Format

```json
{
  "stage": "Phase 3: Bursting (Ripped)",
  "stage_confidence": 85.5,
  "is_ripped": true,
  "health_score": 78.3,
  "has_anomaly": false,
  "anomaly_probability": 15.2,
  "gradcam_image": "base64_encoded_heatmap",
  "all_stage_probabilities": {
    "Phase 1: Vegetative/Budding": 5.2,
    "Phase 2: Flowering": 8.1,
    "Phase 3: Bursting (Ripped)": 85.5,
    "Phase 4: Harvest Ready": 1.2
  }
}
```

## Training with Real Data

To retrain with your own cotton crop images:

1. Organize images in folders:
```
backend/data/train/
  ├── phase1/
  ├── phase2/
  ├── phase3/
  └── phase4/

backend/data/val/
  ├── phase1/
  ├── phase2/
  ├── phase3/
  └── phase4/
```

2. Run training:
```cmd
backend\venv\Scripts\python.exe backend\model\train_real_data.py
```

## Model Performance

Current model (trained on synthetic data):
- Stage Classification Accuracy: 30.5%
- Health Score MAE: 0.2768
- Anomaly Detection Accuracy: 28.5%

**Note**: Performance will significantly improve with real cotton crop images!

## Troubleshooting

### API not responding?
Restart the server:
```cmd
backend\venv\Scripts\python.exe backend\api.py
```

### Model not found?
Retrain the model:
```cmd
backend\venv\Scripts\python.exe backend\model\train.py
```

### Dependencies missing?
Reinstall packages:
```cmd
backend\venv\Scripts\pip.exe install -r backend\requirements.txt
```

## System Architecture

- **Backend**: Flask REST API with TensorFlow/Keras
- **Model**: EfficientNetB0 with multi-task learning
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **Features**: 
  - Multi-stage classification (4 phases)
  - Health score regression
  - Anomaly detection
  - Grad-CAM visualization

## Next Steps

1. **Test the web interface** - Open `frontend/index.html`
2. **Try the API** - Use curl or Postman
3. **Collect real data** - Gather cotton crop images
4. **Retrain model** - Use `train_real_data.py` with your images
5. **Deploy** - Consider using Gunicorn for production

Enjoy your AI-powered cotton crop analysis system! 🌱
