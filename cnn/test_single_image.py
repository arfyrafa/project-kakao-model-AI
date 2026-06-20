import os
import sys
import numpy as np
from PIL import Image

# Fallback mechanism for loading TFLite interpreter
try:
    from ai.edge import lite as tflite
except ImportError:
    try:
        import tflite_runtime.interpreter as tflite
    except ImportError:
        try:
            import tensorflow as tf
            tflite = tf.lite
        except ImportError:
            print("Error: Could not import tflite_runtime or tensorflow.")
            print("Please install tflite_runtime on Raspberry Pi using:")
            print("pip install tflite-runtime")
            sys.exit(1)

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.expanduser("~/cacao_disease_model_cnn_arm.tflite")
IMG_SIZE = 150  # Same as training

CLASS_NAMES = ['black_pod_rot', 'healthy', 'pod_borer']

class TFLiteInference:
    def __init__(self, model_path):
        """Initialize TFLite interpreter"""
        if not os.path.exists(model_path):
            # Fallback path relative to script dir
            fallback_local = os.path.join(SCRIPT_DIR, "tflite_models", "cacao_disease_cnn_float16.tflite")
            if os.path.exists(fallback_local):
                model_path = fallback_local
            else:
                fallback_f32 = os.path.join(SCRIPT_DIR, "tflite_models", "cacao_disease_cnn.tflite")
                if os.path.exists(fallback_f32):
                    model_path = fallback_f32
                else:
                    fallback_arm = os.path.join(SCRIPT_DIR, "cacao_disease_model_cnn_arm.tflite")
                    if os.path.exists(fallback_arm):
                        model_path = fallback_arm
                    else:
                        print(f"Error: Model file tidak ditemukan di '{model_path}'")
                        sys.exit(1)
                        
        if hasattr(tflite, 'Interpreter'):
            self.interpreter = tflite.Interpreter(model_path=model_path)
        else:
            self.interpreter = tflite.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        # Get input and output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Check input type (INT8 vs Float32)
        self.input_type = self.input_details[0]['dtype']
        self.is_int8 = (self.input_type == np.int8 or self.input_type == tf.int8 if 'tf' in sys.modules else False)
        
        print(f"✓ Model loaded from {model_path} (INT8: {self.is_int8})")
    
    def preprocess_image(self, image_path):
        """Preprocess image for inference"""
        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize((IMG_SIZE, IMG_SIZE))
            img_array = np.array(img, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)
            
            if self.is_int8:
                input_scale, input_zero_point = self.input_details[0]['quantization']
                img_array = img_array / input_scale + input_zero_point
                img_array = np.clip(img_array, -128, 127).astype(np.int8)
                
            return img_array
        except Exception as e:
            print(f"  Error: {e}")
            return None
    
    def predict(self, image_path):
        """Run inference on single image"""
        img = self.preprocess_image(image_path)
        if img is None:
            print(f"✗ Failed to load image: {image_path}")
            return None, None
        
        # Set input tensor
        self.interpreter.set_tensor(self.input_details[0]['index'], img)
        
        # Run inference
        self.interpreter.invoke()
        
        # Get output
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        # Get all probabilities (dequantize if INT8)
        all_probs = output[0]
        if self.is_int8:
            output_scale, output_zero_point = self.output_details[0]['quantization']
            all_probs = (all_probs.astype(np.float32) - output_zero_point) * output_scale
            
        pred_class = np.argmax(all_probs)
        
        return pred_class, all_probs

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_single_image.py <image_path>")
        print("\nExample:")
        print("  python test_single_image.py ../cacao_diseases/cacao_photos/healthy/image_0003.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"✗ File not found: {image_path}")
        sys.exit(1)
    
    print("="*60)
    print("CACAO DISEASE CLASSIFICATION - CNN Single Image Test")
    print("="*60)
    
    # Initialize
    inference = TFLiteInference(MODEL_PATH)
    
    # Run inference
    print(f"\n📸 Testing image: {image_path}")
    pred_class, all_probs = inference.predict(image_path)
    
    if pred_class is not None:
        print(f"\n{'='*60}")
        print("PREDICTION RESULTS")
        print(f"{'='*60}")
        
        predicted_class = CLASS_NAMES[pred_class]
        confidence = all_probs[pred_class]
        
        print(f"\n🎯 Predicted Class: {predicted_class.upper()}")
        print(f"📊 Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        
        print(f"\nAll Probabilities:")
        for i, class_name in enumerate(CLASS_NAMES):
            prob = all_probs[i]
            bar = "█" * int(max(0.0, prob) * 30)
            print(f"  {class_name:15} {prob:6.4f} {bar}")
        
        print(f"\n{'='*60}")
    else:
        print("✗ Inference failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
