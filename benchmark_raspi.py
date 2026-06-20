"""
Cacao Disease Classification - Raspberry Pi (ARM) Benchmarking Script
Designed to run directly on Raspberry Pi using tflite_runtime.
Profiles the 6 requested metrics:
  - Task Metrics: Accuracy, Precision, Recall, F1-Score (robust fallback if sklearn is missing)
  - Model Size (MB) and Architectural FLOPs (pre-defined based on type)
  - Inference Latency (ms)
  - Throughput (FPS)
  - Peak Memory (MB) (robust fallback if psutil is missing)
  - Power/Energy Consumption (estimated based on Raspi 4 or Raspi 5 TDP profile)

Usage on Raspberry Pi:
  python benchmark_raspi.py --model path/to/model.tflite --dataset path/to/dataset --model_type cnn --raspi_version 4
"""

import os
import sys
import time
import argparse
import numpy as np
from PIL import Image

# Fallback for TFLite Interpreter loading on Raspberry Pi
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
            print("Please install tflite-runtime on your Raspberry Pi using:")
            print("pip install tflite-runtime")
            sys.exit(1)

# Fallback for psutil (memory & CPU profiling)
HAS_PSUTIL = False
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    pass

# Classes
CLASS_NAMES = ['black_pod_rot', 'healthy', 'pod_borer']

# Hardcoded architectural FLOPs as reference
CNN_FLOPS = 128436938
MOBILENET_FLOPS = 613355858

def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark TFLite model on Raspberry Pi.")
    parser.add_argument('--model', type=str, required=True, help="Path to TFLite model file.")
    parser.add_argument('--dataset', type=str, required=True, help="Path to validation dataset directory (with class subfolders).")
    parser.add_argument('--model_type', type=str, choices=['cnn', 'mobilenet'], default='cnn', help="Model type: 'cnn' or 'mobilenet'.")
    parser.add_argument('--raspi_version', type=int, choices=[4, 5], default=4, help="Raspberry Pi version (4 or 5) for power profile.")
    parser.add_argument('--limit_images', type=int, default=50, help="Limit number of images per class to run faster (default: 50).")
    return parser.parse_args()

def get_memory_usage_mb():
    """Get current RSS memory usage in MB with fallbacks"""
    if HAS_PSUTIL:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    else:
        # Fallback for Linux /proc filesystem
        try:
            with open('/proc/self/status', 'r') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        return int(line.split()[1]) / 1024.0
        except:
            pass
    return 0.0

def calculate_metrics(y_true, y_pred, num_classes=3):
    """Calculate metrics manually (prevents dependency on scikit-learn on Raspi)"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 1. Accuracy
    accuracy = np.mean(y_true == y_pred)
    
    # 2. Confusion Matrix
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
        
    return accuracy, np.mean(precisions), np.mean(recalls), np.mean(f1_scores)

def main():
    args = parse_args()
    
    print("=" * 70)
    print("RASPBERRY PI TFLITE BENCHMARK SYSTEM")
    print(f"Model Type   : {args.model_type.upper()}")
    print(f"Target Pi    : Raspberry Pi {args.raspi_version}")
    print("=" * 70)
    
    # 1. Setup Input parameters
    img_size = 150 if args.model_type == 'cnn' else 224
    
    # Model size
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found.")
        sys.exit(1)
    model_size_mb = os.path.getsize(args.model) / (1024 * 1024)
    flops = CNN_FLOPS if args.model_type == 'cnn' else MOBILENET_FLOPS
    
    # Setup power profile
    # Pi 4: Idle ~ 1.5W, TDP ~ 5.0W
    # Pi 5: Idle ~ 3.0W, TDP ~ 12.0W
    if args.raspi_version == 4:
        idle_power = 1.5
        tdp_power = 5.0
    else:
        idle_power = 3.0
        tdp_power = 12.0
        
    # 2. Scan dataset
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset directory '{args.dataset}' not found.")
        sys.exit(1)
        
    test_files = []
    print("\nScanning dataset directory...")
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(args.dataset, class_name)
        if not os.path.exists(class_dir):
            print(f"  Warning: Subfolder '{class_name}' not found in dataset.")
            continue
            
        imgs = [os.path.join(class_dir, f) for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        imgs.sort()
        
        # Limit images to run faster
        selected_imgs = imgs[:args.limit_images]
        print(f"  {class_name}: Found {len(imgs)} images, selected {len(selected_imgs)} for benchmark.")
        for img_path in selected_imgs:
            test_files.append((img_path, class_idx))
            
    if not test_files:
        print("Error: No test images found.")
        sys.exit(1)
        
    # 3. Load TFLite Model
    print(f"\nLoading model: {args.model}")
    t_start_load = time.time()
    
    if hasattr(tflite, 'Interpreter'):
        interpreter = tflite.Interpreter(model_path=args.model)
    else:
        interpreter = tflite.lite.Interpreter(model_path=args.model)
        
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_type = input_details[0]['dtype']
    is_int8 = (input_type == np.int8 or input_type == np.uint8)
    if is_int8:
        input_scale, input_zero_point = input_details[0]['quantization']
        
    load_time_ms = (time.time() - t_start_load) * 1000
    print(f"✓ Model loaded successfully in {load_time_ms:.2f} ms.")
    
    # 4. Warm-up runs
    print("Performing warm-up runs...")
    warmup_data = np.random.rand(1, img_size, img_size, 3).astype(np.float32)
    if is_int8:
        warmup_data = warmup_data / input_scale + input_zero_point
        warmup_data = np.clip(warmup_data, -128, 127).astype(np.int8)
    interpreter.set_tensor(input_details[0]['index'], warmup_data)
    for _ in range(5):
        interpreter.invoke()
        
    # 5. Benchmarking Loop
    print(f"\nRunning inference on {len(test_files)} images...")
    y_true = []
    y_pred = []
    latencies = []
    
    # Track peak memory
    mem_start = get_memory_usage_mb()
    peak_mem = mem_start
    
    # Track CPU utilization if psutil is available
    if HAS_PSUTIL:
        psutil.cpu_percent(interval=None)
        
    t_start_loop = time.time()
    
    for idx, (img_path, true_label) in enumerate(test_files):
        # Preprocessing (outside of latency clock)
        img = Image.open(img_path).convert('RGB')
        img = img.resize((img_size, img_size))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        
        if is_int8:
            img_array = img_array / input_scale + input_zero_point
            img_array = np.clip(img_array, -128, 127).astype(np.int8)
            
        # Inference & Latency measurement
        t0 = time.time()
        interpreter.set_tensor(input_details[0]['index'], img_array)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        t1 = time.time()
        
        latencies.append((t1 - t0) * 1000) # ms
        pred_label = np.argmax(output[0])
        y_true.append(true_label)
        y_pred.append(pred_label)
        
        # Monitor peak memory
        current_mem = get_memory_usage_mb()
        if current_mem > peak_mem:
            peak_mem = current_mem
            
    t_end_loop = time.time()
    total_time = t_end_loop - t_start_loop
    
    # Get CPU usage
    cpu_usage = 0.0
    if HAS_PSUTIL:
        cpu_usage = psutil.cpu_percent(interval=None)
    else:
        # Fallback estimation: assume 75% load on average during continuous inference
        cpu_usage = 75.0
        
    # 6. Calculate Metrics
    accuracy, precision, recall, f1_score = calculate_metrics(y_true, y_pred)
    mean_latency = np.mean(latencies)
    throughput = len(test_files) / total_time
    
    # Power and Energy estimation
    avg_power = idle_power + (tdp_power * (cpu_usage / 100.0))
    total_energy = avg_power * total_time
    energy_per_image = total_energy / len(test_files)
    
    # 7. Print Results Report
    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS REPORT")
    print("=" * 70)
    print(f"1. Ukuran Model (Model Size)       : {model_size_mb:.2f} MB")
    print(f"2. Operasi Flops (Architectural)  : {flops / 1e6:.2f} MFLOPs")
    print(f"3. Akurasi (Accuracy)              : {accuracy * 100:.2f}%")
    print(f"   Precision / Recall / F1-Score   : {precision:.4f} / {recall:.4f} / {f1_score:.4f}")
    print(f"4. Latensi Inferensi (Latency)     : {mean_latency:.2f} ms per image")
    print(f"   (Min / Median / Max)            : {np.min(latencies):.2f} / {np.median(latencies):.2f} / {np.max(latencies):.2f} ms")
    print(f"5. Throughput (FPS)                : {throughput:.2f} FPS")
    print(f"6. Memori Puncak (Peak Memory)     : {peak_mem:.2f} MB  (Baseline: {mem_start:.2f} MB)")
    print(f"7. Konsumsi Daya & Energi          :")
    print(f"   - Estimasi Rata-rata Daya       : {avg_power:.2f} W  (utilitas CPU: {cpu_usage:.1f}%)")
    print(f"   - Total Energi Terpakai         : {total_energy:.4f} Joules")
    print(f"   - Energi per Gambar (Inference) : {energy_per_image:.6f} Joules")
    print("=" * 70)

if __name__ == '__main__':
    main()
