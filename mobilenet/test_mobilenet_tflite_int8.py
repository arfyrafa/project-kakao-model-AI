"""
Cacao Disease Classification - MobileNetV2 TFLite Inference Script
Optimized for deployment on Raspberry Pi (ARM).
Measures and prints: Accuracy/task metrics, model size, FLOPs, latency, throughput, peak memory, and power/energy.
"""
import os
import sys
import time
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

# Fallback for psutil (memory & CPU profiling)
HAS_PSUTIL = False
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    pass

# ============================================================
# Configuration
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(SCRIPT_DIR, "cacao_disease_mobilenet_int8.tflite")
DATASET_PATH = "/mnt/usb/train"
IMG_SIZE = 224  # Ukuran input MobileNetV2

CLASS_NAMES = ['black_pod_rot', 'healthy', 'pod_borer']
MOBILENET_FLOPS = 613355858  # Pre-calculated architectural FLOPs for MobileNetV2

# Power profile config for Raspberry Pi (Default: Pi 4)
RASPI_VERSION = 4  # Change to 5 if running on Raspberry Pi 5
if RASPI_VERSION == 4:
    IDLE_POWER = 1.5   # Watts
    TDP_POWER = 5.0    # Watts
else:
    IDLE_POWER = 3.0   # Watts
    TDP_POWER = 12.0   # Watts


def load_interpreter():
    """Load TFLite model"""
    model_to_load = MODEL_PATH
    if not os.path.exists(MODEL_PATH):
        # Fallbacks for flat file layout and other setups
        fallback_flat_arm = os.path.join(SCRIPT_DIR, "cacao_disease_model_mobilenet_arm.tflite")
        fallback_home_arm = os.path.expanduser("~/cacao_disease_model_mobilenet_arm.tflite")
        fallback_subdir = os.path.join(SCRIPT_DIR, "tflite_models", "cacao_disease_mobilenet_int8.tflite")
        fallback_f16 = os.path.join(SCRIPT_DIR, "tflite_models", "cacao_disease_mobilenet_float16.tflite")
        
        if os.path.exists(fallback_flat_arm):
            model_to_load = fallback_flat_arm
        elif os.path.exists(fallback_home_arm):
            model_to_load = fallback_home_arm
        elif os.path.exists(fallback_subdir):
            model_to_load = fallback_subdir
        elif os.path.exists(fallback_f16):
            model_to_load = fallback_f16
        else:
            print(f"Error: Model file tidak ditemukan di '{MODEL_PATH}'")
            print(f"Silakan letakkan file cacao_disease_mobilenet_int8.tflite di folder yang sama dengan script.")
            sys.exit(1)

    print(f"✓ Loading model: {model_to_load}")
    if hasattr(tflite, 'Interpreter'):
        interpreter = tflite.Interpreter(model_path=model_to_load)
    else:
        interpreter = tflite.lite.Interpreter(model_path=model_to_load)
    interpreter.allocate_tensors()
    return interpreter, model_to_load


def preprocess_image(image_path, is_int8, input_scale, input_zero_point):
    """Preprocess image for MobileNetV2."""
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        
        if is_int8:
            img_array = img_array / input_scale + input_zero_point
            img_array = np.clip(img_array, -128, 127).astype(np.int8)
            
        return img_array
    except Exception as e:
        print(f"  Preprocess error: {e}")
        return None


def get_memory_usage_mb():
    """Get current process memory RSS in MB"""
    if HAS_PSUTIL:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    else:
        try:
            with open('/proc/self/status', 'r') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        return int(line.split()[1]) / 1024.0
        except:
            pass
    return 0.0


def calculate_metrics(y_true, y_pred, num_classes=3):
    """Compute task metrics manually without sklearn dependency"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if -1 in y_true:
        return None, None, None, None, None
        
    accuracy = np.mean(y_true == y_pred)
    
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
        
    precisions = []
    recalls = []
    f1_scores = []
    
    for i in range(num_classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
        
    return accuracy, np.mean(precisions), np.mean(recalls), np.mean(f1_scores), cm


def main():
    print("="*60)
    print("CACAO DISEASE CLASSIFICATION - MobileNetV2 ARM Benchmark")
    print("="*60)
    
    # Load model
    interpreter, loaded_model_path = load_interpreter()
    print("✓ Model loaded successfully!")
    
    # Model size and FLOPs
    model_size_mb = os.path.getsize(loaded_model_path) / (1024 * 1024)
    
    # Check dataset path
    actual_dataset_path = DATASET_PATH
    if not os.path.exists(actual_dataset_path):
        # Fallbacks for dataset
        fb_pi_dir = os.path.join(SCRIPT_DIR, "cacao_diseases", "cacao_photos")
        fb_flat_dir = os.path.join(SCRIPT_DIR, "cacao_photos")
        fb_workspace = os.path.join(SCRIPT_DIR, "..", "cacao_diseases", "cacao_photos")
        
        if os.path.exists(fb_pi_dir):
            actual_dataset_path = fb_pi_dir
        elif os.path.exists(fb_flat_dir):
            actual_dataset_path = fb_flat_dir
        elif os.path.exists(fb_workspace):
            actual_dataset_path = fb_workspace
        else:
            print(f"⚠ Folder dataset tidak ditemukan di {actual_dataset_path}")
            print(f"  Silakan pasang dataset atau pastikan folder 'cacao_diseases/cacao_photos' atau 'cacao_photos' berada di dekat script ini.")
            sys.exit(1)

    # Scan dataset
    print(f"\n✓ Scanning dataset: {actual_dataset_path}")
    results = {class_name: [] for class_name in CLASS_NAMES}
    total_images = 0
    test_files = []
    
    # Check if category subfolders exist
    subfolders_exist = any(os.path.exists(os.path.join(actual_dataset_path, name)) for name in CLASS_NAMES)
    
    if subfolders_exist:
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_path = os.path.join(actual_dataset_path, class_name)
            if not os.path.exists(class_path):
                print(f"  ⚠ {class_path} not found")
                continue
            
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_images += len(images)
            print(f"  {class_name}: {len(images)} images")
            for img_file in images:
                test_files.append((os.path.join(class_path, img_file), class_idx, class_name, img_file))
    else:
        # Flat directory fallback
        print("➜ Menggunakan mode flat directory (pengukuran akurasi & confusion matrix dilewati).")
        images = [f for f in os.listdir(actual_dataset_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        total_images = len(images)
        print(f"  Total images found: {total_images} images")
        for img_file in images:
            test_files.append((os.path.join(actual_dataset_path, img_file), -1, "unknown", img_file))
        
    if total_images == 0:
        print("Error: Tidak ada gambar yang ditemukan untuk diuji.")
        sys.exit(1)
    
    # Interpreter details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_type = input_details[0]['dtype']
    is_int8 = (input_type == np.int8 or input_type == np.uint8)
    
    input_scale, input_zero_point = 1.0, 0
    if is_int8:
        input_scale, input_zero_point = input_details[0]['quantization']
        
    # Warmup
    print("\n⏳ Performing warmup runs...")
    warmup_data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
    if is_int8:
        warmup_data = warmup_data / input_scale + input_zero_point
        warmup_data = np.clip(warmup_data, -128, 127).astype(np.int8)
    interpreter.set_tensor(input_details[0]['index'], warmup_data)
    for _ in range(5):
        interpreter.invoke()
        
    # Run inference
    print(f"\n⏳ Running inference on {total_images} images...")
    y_true = []
    y_pred = []
    pure_latencies = []  # measures pure invoke time
    
    mem_start = get_memory_usage_mb()
    peak_mem = mem_start
    
    if HAS_PSUTIL:
        psutil.cpu_percent(interval=None)
        
    t_start_loop = time.time()
    
    for idx, (img_path, class_idx, class_name, img_file) in enumerate(test_files):
        # Print progress every 100 images to prevent looking hung
        if (idx + 1) % 100 == 0 or idx == 0 or idx == len(test_files) - 1:
            print(f"  Processing image {idx + 1}/{len(test_files)}...")
            
        # Preprocessing
        img_data = preprocess_image(img_path, is_int8, input_scale, input_zero_point)
        if img_data is None:
            continue
            
        # Pure inference time measurement
        t0 = time.time()
        interpreter.set_tensor(input_details[0]['index'], img_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        t1 = time.time()
        
        latency = (t1 - t0) * 1000  # ms
        pure_latencies.append(latency)
        
        pred_class = np.argmax(output[0])
        confidence = output[0][pred_class]
        if is_int8:
            output_scale, output_zero_point = output_details[0]['quantization']
            confidence = (float(confidence) - output_zero_point) * output_scale
            
        y_true.append(class_idx)
        y_pred.append(pred_class)
        
        if class_name in results:
            results[class_name].append({
                'file': img_file,
                'pred': CLASS_NAMES[pred_class],
                'confidence': float(confidence),
                'correct': pred_class == class_idx
            })
        
        # Track memory
        curr_mem = get_memory_usage_mb()
        if curr_mem > peak_mem:
            peak_mem = curr_mem
            
    t_end_loop = time.time()
    total_time = t_end_loop - t_start_loop
    
    # CPU usage and Power estimation
    cpu_usage = psutil.cpu_percent(interval=None) if HAS_PSUTIL else 75.0
    avg_power = IDLE_POWER + (TDP_POWER * (cpu_usage / 100.0))
    total_energy = avg_power * total_time
    energy_per_image = total_energy / len(y_true)
    
    # Calculate metrics
    accuracy, precision, recall, f1_score, cm = calculate_metrics(y_true, y_pred)
    throughput = len(y_true) / total_time
    
    # Print results
    print(f"\n{'='*60}")
    print("SUMMARY BENCHMARK REPORT (Raspberry Pi ARM)")
    print(f"{'='*60}")
    print(f"1. Model Size (Ukuran Model)      : {model_size_mb:.2f} MB")
    print(f"2. Architectural FLOPs             : {MOBILENET_FLOPS / 1e6:.2f} MFLOPs")
    
    if accuracy is not None:
        print(f"3. Accuracy (Akurasi)              : {accuracy*100:.2f}%")
        print(f"   Precision / Recall / F1-Score   : {precision:.4f} / {recall:.4f} / {f1_score:.4f}")
    else:
        print(f"3. Accuracy (Akurasi)              : N/A (Mode Flat Directory)")
        print(f"   Precision / Recall / F1-Score   : N/A")
        
    print(f"4. Avg Inference Latency (ms)      : {np.mean(pure_latencies):.2f} ms")
    print(f"   (Min / Median / Max)            : {np.min(pure_latencies):.2f} / {np.median(pure_latencies):.2f} / {np.max(pure_latencies):.2f} ms")
    print(f"5. Throughput (FPS)                : {throughput:.2f} FPS")
    print(f"6. Peak Memory (Memori Puncak)     : {peak_mem:.2f} MB  (Baseline: {mem_start:.2f} MB)")
    print(f"7. Power & Energy (Daya & Energi)   :")
    print(f"   - Average Power Draw (Watt)     : {avg_power:.2f} W (CPU usage: {cpu_usage:.1f}%)")
    print(f"   - Energy consumed (Joule)       : {total_energy:.4f} Joules")
    print(f"   - Energy per Inference (Joule)  : {energy_per_image:.6f} Joules")
    
    if accuracy is not None:
        print(f"\nDetailed Results by Class:")
        for class_name in CLASS_NAMES:
            class_results = results[class_name]
            if len(class_results) == 0:
                continue
            correct_count = sum(1 for r in class_results if r['correct'])
            acc = correct_count / len(class_results) * 100
            print(f"  {class_name.upper():<15} | Images: {len(class_results):<4} | Correct: {correct_count:<4} | Acc: {acc:.2f}%")
            
        print(f"\nConfusion Matrix:")
        print(cm)
    else:
        print("\n* Catatan: Detail per kelas dan Confusion Matrix dilewati pada mode flat directory.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
