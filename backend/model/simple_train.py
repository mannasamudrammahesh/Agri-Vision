import os
import numpy as np
import keras
from keras import layers, models

# Create a simple, fast model for demonstration
def create_simple_model():
    """Create a lightweight CNN model"""
    inputs = keras.Input(shape=(224, 224, 3))
    
    # Simple CNN architecture
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    
    # Outputs
    stage_output = layers.Dense(4, activation='softmax', name='stage_output')(x)
    health_output = layers.Dense(1, activation='sigmoid', name='health_output')(x)
    anomaly_output = layers.Dense(1, activation='sigmoid', name='anomaly_output')(x)
    
    model = models.Model(inputs=inputs, outputs=[stage_output, health_output, anomaly_output])
    return model

def create_quick_dataset(num_samples=200):
    """Create small synthetic dataset"""
    print("Creating quick dataset...")
    X = []
    y_stage = []
    y_health = []
    y_anomaly = []
    
    for i in range(num_samples):
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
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

if __name__ == '__main__':
    print("Creating simple model...")
    model = create_simple_model()
    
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
    
    print(model.summary())
    
    X, y = create_quick_dataset(200)
    
    print("\nTraining model (fast)...")
    model.fit(X, y, epochs=10, batch_size=32, validation_split=0.2, verbose=1)
    
    os.makedirs('backend/models', exist_ok=True)
    model.save('backend/models/cotton_classifier_final.h5')
    print("\n✓ Model saved to backend/models/cotton_classifier_final.h5")
