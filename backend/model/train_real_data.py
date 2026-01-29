"""
Training script for real cotton crop dataset
Modify this file to use your own images
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from model import CottonClassifier
from data_augmentation import CottonDataAugmentation
from sklearn.model_selection import train_test_split
import json

# Configuration
CONFIG = {
    'data_dir': 'data',  # Root directory containing train/val folders
    'img_size': (224, 224),
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'validation_split': 0.2
}

def load_real_dataset():
    """
    Load real cotton crop images from organized folders
    
    Expected structure:
    data/
    ├── train/
    │   ├── phase1/  (Vegetative/Budding)
    │   ├── phase2/  (Flowering)
    │   ├── phase3/  (Bursting/Ripped)
    │   └── phase4/  (Harvest Ready)
    └── val/
        ├── phase1/
        ├── phase2/
        ├── phase3/
        └── phase4/
    """
    
    train_dir = os.path.join(CONFIG['data_dir'], 'train')
    val_dir = os.path.join(CONFIG['data_dir'], 'val')
    
    if not os.path.exists(train_dir):
        print(f"Error: Training directory not found: {train_dir}")
        print("Please create the data directory structure first.")
        return None, None
    
    # Load training data
    print("Loading training data...")
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=CONFIG['img_size'],
        batch_size=CONFIG['batch_size'],
        label_mode='categorical',
        shuffle=True,
        seed=42
    )
    
    # Load validation data
    if os.path.exists(val_dir):
        print("Loading validation data...")
        val_ds = keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=CONFIG['img_size'],
            batch_size=CONFIG['batch_size'],
            label_mode='categorical',
            shuffle=False
        )
    else:
        print("Validation directory not found. Using validation split from training data.")
        # Split training data
        train_size = int(0.8 * len(train_ds))
        val_ds = train_ds.skip(train_size)
        train_ds = train_ds.take(train_size)
    
    # Add augmentation to training data
    augmentation = CottonDataAugmentation.get_augmentation_layer()
    
    def augment_data(images, labels):
        images = augmentation(images, training=True)
        # For multi-output model, we need to create dummy health and anomaly labels
        # In production, load these from a CSV file
        batch_size = tf.shape(images)[0]
        health_labels = tf.random.uniform([batch_size, 1], 0.6, 1.0)
        anomaly_labels = tf.cast(tf.random.uniform([batch_size, 1]) > 0.7, tf.float32)
        return images, {'stage': labels, 'health': health_labels, 'anomaly': anomaly_labels}
    
    def prepare_val_data(images, labels):
        batch_size = tf.shape(images)[0]
        health_labels = tf.random.uniform([batch_size, 1], 0.6, 1.0)
        anomaly_labels = tf.cast(tf.random.uniform([batch_size, 1]) > 0.7, tf.float32)
        return images, {'stage': labels, 'health': health_labels, 'anomaly': anomaly_labels}
    
    train_ds = train_ds.map(augment_data, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(prepare_val_data, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Optimize performance
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    
    return train_ds, val_ds

def load_labels_from_csv(csv_path='data/labels.csv'):
    """
    Load health scores and anomaly labels from CSV
    
    CSV format:
    filename,phase,health_score,has_anomaly
    cotton001.jpg,0,0.85,0
    cotton002.jpg,1,0.92,0
    """
    import pandas as pd
    
    if not os.path.exists(csv_path):
        print(f"Labels file not found: {csv_path}")
        print("Using random labels for health and anomaly detection.")
        return None
    
    df = pd.read_csv(csv_path)
    return df

def train_with_real_data():
    """Train model with real cotton crop images"""
    
    print("="*60)
    print("Cotton Classifier Training - Real Data")
    print("="*60)
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Load dataset
    train_ds, val_ds = load_real_dataset()
    
    if train_ds is None:
        print("\nFalling back to synthetic data for demonstration...")
        from train import train_model
        return train_model()
    
    # Create model
    print("\nBuilding model...")
    classifier = CottonClassifier(input_shape=(*CONFIG['img_size'], 3), num_classes=4)
    model = classifier.build_model()
    classifier.compile_model(learning_rate=CONFIG['learning_rate'])
    
    print("\nModel Summary:")
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/cotton_classifier_best.h5',
            monitor='val_stage_accuracy',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_stage_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.CSVLogger('models/training_log.csv'),
        keras.callbacks.TensorBoard(log_dir='logs')
    ]
    
    # Train
    print("\n" + "="*60)
    print("Starting Training...")
    print("="*60)
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=CONFIG['epochs'],
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save('models/cotton_classifier_final.h5')
    print("\n✓ Model saved to models/cotton_classifier_final.h5")
    
    # Save training history
    with open('models/training_history.json', 'w') as f:
        json.dump(history.history, f, indent=2)
    print("✓ Training history saved to models/training_history.json")
    
    # Evaluate
    print("\n" + "="*60)
    print("Final Evaluation")
    print("="*60)
    
    results = model.evaluate(val_ds, verbose=1)
    
    print("\nValidation Results:")
    print(f"  Stage Accuracy: {results[4]*100:.2f}%")
    print(f"  Health MAE: {results[5]:.4f}")
    print(f"  Anomaly Accuracy: {results[6]*100:.2f}%")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Start the API: python backend/api.py")
    print("2. Open frontend/index.html in your browser")
    print("3. Upload cotton images to test the model")
    
    return model, history

if __name__ == "__main__":
    train_with_real_data()
