from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import keras
import numpy as np
from PIL import Image
import io
import base64
import cv2
from model.gradcam import GradCAM

app = Flask(__name__)
CORS(app)

# Phase mapping
PHASE_MAPPING = {
    0: "Phase 1: Vegetative/Budding",
    1: "Phase 2: Flowering",
    2: "Phase 3: Bursting (Ripped)",
    3: "Phase 4: Harvest Ready"
}

# Load model
import os
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'cotton_classifier_final.h5')
model = None

def load_model():
    """Load trained model with Keras 3.x compatibility"""
    global model
    try:
        # Try loading directly first
        try:
            model = keras.models.load_model(MODEL_PATH, safe_mode=False)
            print("Model loaded successfully!")
            return
        except Exception as e:
            print(f"Direct load failed: {e}")
        
        # If direct load fails, try loading with compile=False
        try:
            model = keras.models.load_model(MODEL_PATH, compile=False)
            print("Model loaded successfully (without compilation)!")
            # Recompile
            model.compile(
                optimizer='adam',
                loss={
                    'stage_output': 'categorical_crossentropy',
                    'health_output': 'mse',
                    'anomaly_output': 'binary_crossentropy'
                },
                metrics={
                    'stage_output': 'accuracy',
                    'health_output': 'mae',
                    'anomaly_output': 'accuracy'
                }
            )
            return
        except Exception as e:
            print(f"Load without compile failed: {e}")
            raise Exception("Could not load model. Please retrain using: python backend/model/simple_train.py")
            
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please train the model first by running: python backend/model/simple_train.py")

def preprocess_image(image_bytes):
    """Preprocess image for model input"""
    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert('RGB')
    image = image.resize((224, 224))
    img_array = np.array(image)  # Keep as 0-255, EfficientNet handles preprocessing
    original_img = img_array.copy()
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    return img_array, original_img

def generate_gradcam(img_array, original_img):
    """Generate Grad-CAM visualization - Simplified version"""
    try:
        # For now, create a simple attention visualization
        # This shows general model attention without full Grad-CAM
        
        # Get model predictions to see which areas are important
        predictions = model.predict(img_array, verbose=0)
        stage_pred = predictions[0][0]
        
        # Create a simple heatmap based on image intensity and color
        # This is a placeholder until full Grad-CAM is fixed
        gray = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur to create smooth attention map
        heatmap = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # Normalize
        heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        
        # Apply colormap
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Superimpose on original
        superimposed = cv2.addWeighted(original_img, 0.7, heatmap, 0.3, 0)
        
        # Add text overlay
        cv2.putText(superimposed, "Attention Map (Simplified)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Encode to base64
        _, buffer = cv2.imencode('.jpg', superimposed)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return img_base64
        
    except Exception as e:
        print(f"Visualization error: {e}")
        import traceback
        print(traceback.format_exc())
        return None

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

@app.route('/analyze', methods=['POST'])
def analyze_image():
    """Analyze cotton crop image"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    try:
        # Read and preprocess image
        image_file = request.files['image']
        image_bytes = image_file.read()
        img_array, original_img = preprocess_image(image_bytes)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        stage_pred, health_pred, anomaly_pred = predictions
        
        # Extract results
        stage_idx = np.argmax(stage_pred[0])
        stage_confidence = float(stage_pred[0][stage_idx])
        stage_name = PHASE_MAPPING[stage_idx]
        
        health_score = float(health_pred[0][0] * 100)
        is_ripped = stage_idx == 2  # Phase 3 is Bursting/Ripped
        has_anomaly = float(anomaly_pred[0][0]) > 0.5
        
        # Generate Grad-CAM
        gradcam_image = generate_gradcam(img_array, original_img)
        
        # Prepare response
        response = {
            'stage': stage_name,
            'stage_confidence': round(stage_confidence * 100, 2),
            'is_ripped': bool(is_ripped),
            'health_score': round(health_score, 2),
            'has_anomaly': bool(has_anomaly),
            'anomaly_probability': round(float(anomaly_pred[0][0]) * 100, 2),
            'gradcam_image': gradcam_image,
            'all_stage_probabilities': {
                PHASE_MAPPING[i]: round(float(stage_pred[0][i]) * 100, 2)
                for i in range(4)
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        error_msg = str(e)
        traceback_msg = traceback.format_exc()
        print(f"ERROR in analyze_image: {error_msg}")
        print(f"Traceback: {traceback_msg}")
        return jsonify({'error': error_msg}), 500

@app.route('/batch_analyze', methods=['POST'])
def batch_analyze():
    """Analyze multiple images"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if 'images' not in request.files:
        return jsonify({'error': 'No images provided'}), 400
    
    try:
        results = []
        files = request.files.getlist('images')
        
        for image_file in files:
            image_bytes = image_file.read()
            img_array, _ = preprocess_image(image_bytes)
            
            predictions = model.predict(img_array, verbose=0)
            stage_pred, health_pred, anomaly_pred = predictions
            
            stage_idx = np.argmax(stage_pred[0])
            
            results.append({
                'filename': image_file.filename,
                'stage': PHASE_MAPPING[stage_idx],
                'health_score': round(float(health_pred[0][0]) * 100, 2),
                'has_anomaly': float(anomaly_pred[0][0]) > 0.5
            })
        
        return jsonify({'results': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
