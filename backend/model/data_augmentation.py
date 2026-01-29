import tensorflow as tf
import keras
from keras import layers
import numpy as np

class CottonDataAugmentation:
    """Robust data augmentation for agricultural images"""
    
    @staticmethod
    def get_augmentation_layer():
        """Create augmentation layer for training"""
        return tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.3),
            layers.RandomZoom(0.2),
            layers.RandomTranslation(0.2, 0.2),
            layers.RandomBrightness(0.3),
            layers.RandomContrast(0.3),
        ])
    
    @staticmethod
    def add_noise(image, noise_factor=0.1):
        """Add Gaussian noise to simulate dust/mud"""
        noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=noise_factor)
        noisy_image = image + noise
        return tf.clip_by_value(noisy_image, 0.0, 1.0)
    
    @staticmethod
    def adjust_lighting(image):
        """Simulate different lighting conditions"""
        # Random gamma correction
        gamma = tf.random.uniform([], 0.5, 1.5)
        image = tf.pow(image, gamma)
        
        # Random hue shift
        image = tf.image.random_hue(image, 0.1)
        
        # Random saturation
        image = tf.image.random_saturation(image, 0.5, 1.5)
        
        return tf.clip_by_value(image, 0.0, 1.0)
    
    @staticmethod
    def create_training_dataset(image_paths, labels, batch_size=32, img_size=(224, 224)):
        """Create augmented training dataset"""
        
        def load_and_preprocess(path, label):
            image = tf.io.read_file(path)
            image = tf.image.decode_jpeg(image, channels=3)
            image = tf.image.resize(image, img_size)
            image = image / 255.0
            return image, label
        
        def augment(image, label):
            # Apply augmentation
            aug_layer = CottonDataAugmentation.get_augmentation_layer()
            image = aug_layer(image, training=True)
            
            # Randomly add noise
            if tf.random.uniform([]) > 0.5:
                image = CottonDataAugmentation.add_noise(image)
            
            # Randomly adjust lighting
            if tf.random.uniform([]) > 0.5:
                image = CottonDataAugmentation.adjust_lighting(image)
            
            return image, label
        
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
        dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.shuffle(1000)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    @staticmethod
    def create_validation_dataset(image_paths, labels, batch_size=32, img_size=(224, 224)):
        """Create validation dataset without augmentation"""
        
        def load_and_preprocess(path, label):
            image = tf.io.read_file(path)
            image = tf.image.decode_jpeg(image, channels=3)
            image = tf.image.resize(image, img_size)
            image = image / 255.0
            return image, label
        
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
        dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
