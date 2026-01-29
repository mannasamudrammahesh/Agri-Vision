import os
import numpy as np
import tensorflow as tf
import keras
from model import CottonClassifier
from data_augmentation import CottonDataAugmentation
from sklearn.model_selection import train_test_split

# Phase mapping
PHASE_MAPPING = {
    0: "Phase 1: Vegetative/Budding",
    1: "Phase 2: Flowering",
    2: "Phase 3: Bursting (Ripped)",
    3: "Phase 4: Harvest Ready"
}

def create_synthetic_dataset(num_samples=1000):
    """Create synthetic dataset for demonstration"""
    print("Creating synthetic dataset...")
    
    # Create directories
    os.makedirs('data/train', exist_ok=True)
    os.makedirs('data/val', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Generate synthetic images
    X = []
    y_stage = []
    y_health = []
    y_anomaly = []
    
    for i in range(num_samples):
        # Create random image (224x224x3)
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Random labels
        stage = np.random.randint(0, 4)
        health = np.random.uniform(0.5, 1.0)
        anomaly = 1 if np.random.random() > 0.7 else 0
        
        X.append(img)
        y_stage.append(stage)
        y_health.append(health)
        y_anomaly.append(anomaly)
    
    X = np.array(X) / 255.0
    y_stage = keras.utils.to_categorical(y_stage, 4)
    y_health = np.array(y_health)
    y_anomaly = np.array(y_anomaly)
    
    return X, {'stage_output': y_stage, 'health_output': y_health, 'anomaly_output': y_anomaly}

def train_model():
    """Train the cotton classifier model"""
    print("Initializing Cotton Classifier...")
    
    # Create model
    classifier = CottonClassifier(input_shape=(224, 224, 3), num_classes=4)
    model = classifier.build_model()
    classifier.compile_model(learning_rate=0.001)
    
    print(model.summary())
    
    # Create synthetic dataset
    X, y = create_synthetic_dataset(num_samples=1000)
    
    # Split data
    indices = np.arange(len(X))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    X_train, X_val = X[train_idx], X[val_idx]
    y_train = {k: v[train_idx] for k, v in y.items()}
    y_val = {k: v[val_idx] for k, v in y.items()}
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/cotton_classifier_best.h5',
            monitor='val_stage_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_stage_output_accuracy',
            mode='max',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save('models/cotton_classifier_final.h5')
    print("\nModel saved to models/cotton_classifier_final.h5")
    
    # Evaluate
    print("\nEvaluating model...")
    results = model.evaluate(X_val, y_val, verbose=1)
    print(f"\nValidation Results:")
    print(f"Stage Accuracy: {results[4]:.4f}")
    print(f"Health MAE: {results[5]:.4f}")
    print(f"Anomaly Accuracy: {results[6]:.4f}")
    
    return model, history

if __name__ == "__main__":
    train_model()
