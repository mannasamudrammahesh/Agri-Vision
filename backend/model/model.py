import tensorflow as tf
import keras
from keras import layers, models, ops
from keras.applications import EfficientNetB0

class CottonClassifier:
    def __init__(self, input_shape=(224, 224, 3), num_classes=4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self):
        """Build CNN model with EfficientNet backbone"""
        # Use weights=None to avoid the shape mismatch issue
        base_model = EfficientNetB0(
            include_top=False,
            weights=None,  # Train from scratch to avoid shape mismatch
            input_shape=self.input_shape,
            pooling=None
        )
        
        # All layers trainable since we're not using pretrained weights
        for layer in base_model.layers:
            layer.trainable = True
        
        inputs = keras.Input(shape=self.input_shape)
        
        # Base model (EfficientNet handles its own preprocessing)
        x = base_model(inputs, training=False)
        
        # Classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Stage classification output
        stage_output = layers.Dense(self.num_classes, activation='softmax', name='stage_output')(x)
        
        # Health score regression output
        health_output = layers.Dense(1, activation='sigmoid', name='health_output')(x)
        
        # Anomaly detection output
        anomaly_output = layers.Dense(1, activation='sigmoid', name='anomaly_output')(x)
        
        self.model = models.Model(
            inputs=inputs,
            outputs=[stage_output, health_output, anomaly_output]
        )
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compile model with multiple losses"""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss={
                'stage_output': 'categorical_crossentropy',
                'health_output': 'mse',
                'anomaly_output': 'binary_crossentropy'
            },
            loss_weights={
                'stage_output': 1.0,
                'health_output': 0.5,
                'anomaly_output': 0.5
            },
            metrics={
                'stage_output': ['accuracy'],
                'health_output': ['mae'],
                'anomaly_output': ['accuracy']
            }
        )
        
    def get_gradcam_model(self):
        """Get model for Grad-CAM visualization"""
        last_conv_layer = None
        for layer in reversed(self.model.layers):
            if isinstance(layer, layers.Conv2D):
                last_conv_layer = layer
                break
        
        if last_conv_layer is None:
            # Find last conv layer in base model
            for layer in self.model.layers:
                if hasattr(layer, 'layers'):
                    for sublayer in reversed(layer.layers):
                        if isinstance(sublayer, layers.Conv2D):
                            last_conv_layer = sublayer
                            break
                    if last_conv_layer:
                        break
        
        gradcam_model = models.Model(
            inputs=self.model.inputs,
            outputs=[self.model.get_layer(last_conv_layer.name).output, 
                    self.model.output]
        )
        return gradcam_model, last_conv_layer.name
