"""
Cacao Disease Classification - Benchmarking Suite
Compares CNN and MobileNetV2 models before and after TFLite optimization.
Profiles:
  - Task Metrics: Accuracy, Precision, Recall, F1-Score
  - Model Size (MB)
  - FLOPs
  - Inference Latency (ms) - Mean, Median, Min, Max
  - Throughput (FPS)
  - Peak Memory (MB)
  - Power/Energy Consumption (Watts / Joules)

Usage:
  # To run the complete benchmark:
  c:\\Users\\LENOVO\\anaconda3\\envs\\ML\\python.exe benchmark.py --num_images 50
"""

import os
import sys
import time
import json
import argparse
import subprocess
import numpy as np
from PIL import Image

# Reconfigure stdout/stderr for UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Configuration
CLASS_NAMES = ['black_pod_rot', 'healthy', 'pod_borer']
CPU_TDP = 15.0  # AMD Ryzen 7 3700U TDP in Watts
BASE_IDLE_POWER = 2.0  # Estimated idle power of CPU in Watts

MODELS_TO_BENCHMARK = [
    {
        'id': 'cnn_keras',
        'name': 'CNN (Sebelum Optimasi - Keras .h5)',
        'type': 'cnn',
        'format': 'keras',
        'path': 'cnn/cacao_disease_model.h5',
        'img_size': 150
    },
    {
        'id': 'cnn_tflite_f32',
        'name': 'CNN (Sesudah Optimasi - TFLite Float32)',
        'type': 'cnn',
        'format': 'tflite',
        'path': 'cnn/tflite_models/cacao_disease_cnn.tflite',
        'img_size': 150
    },
    {
        'id': 'cnn_tflite_f16',
        'name': 'CNN (Sesudah Optimasi - TFLite Float16)',
        'type': 'cnn',
        'format': 'tflite',
        'path': 'cnn/tflite_models/cacao_disease_cnn_float16.tflite',
        'img_size': 150
    },
    {
        'id': 'cnn_tflite_dynamic',
        'name': 'CNN (Sesudah Optimasi - TFLite Dynamic)',
        'type': 'cnn',
        'format': 'tflite',
        'path': 'cnn/tflite_models/cacao_disease_cnn_dynamic.tflite',
        'img_size': 150
    },
    {
        'id': 'cnn_tflite_int8',
        'name': 'CNN (Sesudah Optimasi - TFLite Int8)',
        'type': 'cnn',
        'format': 'tflite',
        'path': 'cnn/tflite_models/cacao_disease_cnn_int8.tflite',
        'img_size': 150
    },
    {
        'id': 'mobilenet_keras',
        'name': 'MobileNetV2 (Sebelum Optimasi - Keras .keras)',
        'type': 'mobilenet',
        'format': 'keras',
        'path': 'mobilenet/cacao_disease_mobilenet_model.keras',
        'img_size': 224
    },
    {
        'id': 'mobilenet_tflite_f32',
        'name': 'MobileNetV2 (Sesudah Optimasi - TFLite Float32)',
        'type': 'mobilenet',
        'format': 'tflite',
        'path': 'mobilenet/tflite_models/cacao_disease_mobilenet.tflite',
        'img_size': 224
    },
    {
        'id': 'mobilenet_tflite_f16',
        'name': 'MobileNetV2 (Sesudah Optimasi - TFLite Float16)',
        'type': 'mobilenet',
        'format': 'tflite',
        'path': 'mobilenet/tflite_models/cacao_disease_mobilenet_float16.tflite',
        'img_size': 224
    },
    {
        'id': 'mobilenet_tflite_dynamic',
        'name': 'MobileNetV2 (Sesudah Optimasi - TFLite Dynamic)',
        'type': 'mobilenet',
        'format': 'tflite',
        'path': 'mobilenet/tflite_models/cacao_disease_mobilenet_dynamic.tflite',
        'img_size': 224
    },
    {
        'id': 'mobilenet_tflite_int8',
        'name': 'MobileNetV2 (Sesudah Optimasi - TFLite Int8)',
        'type': 'mobilenet',
        'format': 'tflite',
        'path': 'mobilenet/tflite_models/cacao_disease_mobilenet_int8.tflite',
        'img_size': 224
    }
]

# Helper functions for FLOPs calculation
def get_keras_flops(model_path, model_type, img_size):
    """Calculate FLOPs for Keras models using TensorFlow's profiler"""
    try:
        import tensorflow as tf
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph
        
        # Prevent tensorflow from printing unnecessary debug logs
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        
        model = tf.keras.models.load_model(model_path)
        
        if model_type == 'mobilenet':
            # MobileNet contains training data augmentation layers which cause graph trace errors
            # Construct a sub-network bypassing the augmentation layers (index 1 to 3)
            x_in = tf.keras.Input(shape=(img_size, img_size, 3))
            x = model.layers[0](x_in) # rescaling
            x = model.layers[4](x) # mobilenetv2_1.00_224
            x = model.layers[5](x) # global_average_pooling2d
            x = model.layers[6](x) # dense
            x_out = model.layers[8](x) # dense_1 (skip dropout)
            eval_model = tf.keras.Model(inputs=x_in, outputs=x_out)
        else:
            # For CNN, we can use the model directly
            eval_model = model
            
        input_sig = [tf.TensorSpec([1, img_size, img_size, 3], tf.float32)]
        concrete_func = tf.function(lambda x: eval_model(x)).get_concrete_function(input_sig)
        frozen_func, graph_def = convert_variables_to_constants_v2_as_graph(concrete_func)
        
        with tf.Graph().as_default() as graph:
            tf.import_graph_def(graph_def, name='')
            run_meta = tf.compat.v1.RunMetadata()
            opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            flops = tf.compat.v1.profiler.profile(graph=graph, run_meta=run_meta, cmd='op', options=opts)
            if flops is not None:
                return flops.total_float_ops
            return 0
    except Exception as e:
        print(f"  Warning: FLOPs calculation failed for {model_path}: {e}", file=sys.stderr)
        return 0

# Runner for single model execution (to isolate memory space)
def run_single_model_benchmark(model_id, image_list_path):
    # Retrieve model config
    config = next((m for m in MODELS_TO_BENCHMARK if m['id'] == model_id), None)
    if not config:
        print(f"Error: Model ID {model_id} not found.")
        sys.exit(1)
        
    # Load dataset paths
    with open(image_list_path, 'r') as f:
        images_to_test = json.load(f)
        
    import tensorflow as tf
    import psutil
    from sklearn.metrics import precision_recall_fscore_support
    
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    
    # 1. Load model
    load_start_time = time.time()
    model = None
    interpreter = None
    input_details = None
    output_details = None
    is_int8 = False
    input_scale, input_zero_point = 1.0, 0
    output_scale, output_zero_point = 1.0, 0
    
    if config['format'] == 'keras':
        model = tf.keras.models.load_model(config['path'])
    else:
        interpreter = tf.lite.Interpreter(model_path=config['path'])
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        input_type = input_details[0]['dtype']
        is_int8 = (input_type == np.int8 or input_type == np.uint8)
        if is_int8:
            input_scale, input_zero_point = input_details[0]['quantization']
            output_scale, output_zero_point = output_details[0]['quantization']
            
    load_time = (time.time() - load_start_time) * 1000
    
    # 2. Warm-up
    warmup_img = np.random.rand(1, config['img_size'], config['img_size'], 3).astype(np.float32)
    if config['format'] == 'keras':
        for _ in range(5):
            _ = model(warmup_img, training=False)
    else:
        if is_int8:
            warmup_img_quant = (warmup_img * 255.0 / input_scale + input_zero_point)
            warmup_img_quant = np.clip(warmup_img_quant, -128, 127).astype(np.int8)
            interpreter.set_tensor(input_details[0]['index'], warmup_img_quant)
        else:
            interpreter.set_tensor(input_details[0]['index'], warmup_img)
        for _ in range(5):
            interpreter.invoke()
            
    # 3. CPU baseline
    process = psutil.Process(os.getpid())
    # Reset CPU monitoring
    psutil.cpu_percent(interval=None)
    time.sleep(0.1)
    
    # 4. Inference Loop
    y_true = []
    y_pred = []
    latencies = []
    
    start_cpu_usage = psutil.cpu_percent(interval=None)
    loop_start_time = time.time()
    
    for item in images_to_test:
        img_path = item['path']
        true_class_idx = item['label_idx']
        
        # Preprocessing (outside of latency measurement)
        img = Image.open(img_path).convert('RGB')
        img = img.resize((config['img_size'], config['img_size']))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        
        if config['format'] == 'keras':
            # Measure Keras Inference Latency
            t0 = time.time()
            output = model(img_array, training=False)
            t1 = time.time()
            pred_class = np.argmax(output.numpy()[0])
        else:
            # Preprocess quantization for INT8
            if is_int8:
                img_array = img_array / input_scale + input_zero_point
                img_array = np.clip(img_array, -128, 127).astype(np.int8)
                
            # Measure TFLite Inference Latency
            t0 = time.time()
            interpreter.set_tensor(input_details[0]['index'], img_array)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]['index'])
            t1 = time.time()
            pred_class = np.argmax(output[0])
            
        latencies.append((t1 - t0) * 1000) # milliseconds
        y_true.append(true_class_idx)
        y_pred.append(pred_class)
        
    loop_end_time = time.time()
    total_time = loop_end_time - loop_start_time
    avg_cpu_usage = psutil.cpu_percent(interval=None)
    
    # 5. Calculate Metrics
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    accuracy = np.mean(y_true == y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    
    mean_latency = np.mean(latencies)
    median_latency = np.median(latencies)
    min_latency = np.min(latencies)
    max_latency = np.max(latencies)
    
    throughput = len(images_to_test) / total_time
    
    # Estimate power/energy consumption
    # Average Power (W) = Baseline + (TDP * CPU% / 100)
    avg_power = BASE_IDLE_POWER + (CPU_TDP * (avg_cpu_usage / 100.0))
    total_energy_j = avg_power * total_time
    
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'mean_latency_ms': float(mean_latency),
        'median_latency_ms': float(median_latency),
        'min_latency_ms': float(min_latency),
        'max_latency_ms': float(max_latency),
        'throughput_fps': float(throughput),
        'avg_cpu_usage_pct': float(avg_cpu_usage),
        'avg_power_watts': float(avg_power),
        'total_energy_joules': float(total_energy_j),
        'load_time_ms': float(load_time)
    }
    
    # Output to stdout as JSON
    print("===RESULT_START===")
    print(json.dumps(results))
    print("===RESULT_END===")


# Coordinator logic
def run_coordinator_benchmark(num_images_per_class, dataset_dir):
    print("=" * 70)
    print("CACAO DISEASE CLASSIFICATION - BENCHMARKING SUITE")
    print(f"Platform: Windows, CPU: AMD Ryzen 7 3700U (TDP: {CPU_TDP}W)")
    print(f"Benchmark Dataset: {dataset_dir} ({num_images_per_class} images/class)")
    print("=" * 70)
    
    # 1. Select benchmark images deterministically
    import random
    random.seed(42)
    np.random.seed(42)
    
    benchmark_images = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.exists(class_path):
            print(f"Error: Class directory {class_path} not found.")
            sys.exit(1)
            
        all_imgs = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        all_imgs.sort() # Deterministic sorting
        
        if len(all_imgs) < num_images_per_class:
            print(f"Warning: Only {len(all_imgs)} images found in {class_name}, using all of them.")
            selected_imgs = all_imgs
        else:
            selected_imgs = random.sample(all_imgs, num_images_per_class)
            
        for img_name in selected_imgs:
            benchmark_images.append({
                'path': os.path.join(class_path, img_name),
                'class': class_name,
                'label_idx': class_idx
            })
            
    # Save the selected images to a temporary JSON list
    temp_list_path = 'temp_benchmark_images.json'
    with open(temp_list_path, 'w') as f:
        json.dump(benchmark_images, f)
        
    # Get FLOPs of parent Keras models
    print("\n[1/3] Calculating parent model architectural FLOPs...")
    cnn_flops = get_keras_flops('cnn/cacao_disease_model.h5', 'cnn', 150)
    mobilenet_flops = get_keras_flops('mobilenet/cacao_disease_mobilenet_model.keras', 'mobilenet', 224)
    print(f"  [OK] CNN Architectural FLOPs: {cnn_flops:,}")
    print(f"  [OK] MobileNetV2 Architectural FLOPs: {mobilenet_flops:,}")
    
    aggregated_results = []
    
    print("\n[2/3] Running inference and profiling models in isolated subprocesses...")
    import psutil
    
    for config in MODELS_TO_BENCHMARK:
        print(f"  --> Profiling {config['name']}...")
        model_path = config['path']
        if not os.path.exists(model_path):
            print(f"    [!] Model file not found at {model_path}. Skipping.")
            continue
            
        # Get file size
        file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        # Calculate theoretical architectural FLOPs
        flops = cnn_flops if config['type'] == 'cnn' else mobilenet_flops
        
        # Run subprocess
        cmd = [
            sys.executable,
            __file__,
            '--run_single',
            '--model_id', config['id'],
            '--image_list', temp_list_path
        ]
        
        # Spawn process and track peak memory
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        # Track memory usage of the process and child processes
        peak_memory_bytes = 0
        try:
            ps_proc = psutil.Process(p.pid)
            while p.poll() is None:
                try:
                    mem = ps_proc.memory_info().rss
                    for child in ps_proc.children(recursive=True):
                        mem += child.memory_info().rss
                    if mem > peak_memory_bytes:
                        peak_memory_bytes = mem
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                time.sleep(0.05)
        except Exception:
            pass
            
        stdout, stderr = p.communicate()
        
        # Parse output JSON
        result_json_str = ""
        in_result = False
        for line in stdout.splitlines():
            if line == "===RESULT_START===":
                in_result = True
                continue
            elif line == "===RESULT_END===":
                in_result = False
                continue
            if in_result:
                result_json_str += line
                
        if not result_json_str:
            print(f"    [!] Subprocess profiling failed. Stderr:")
            print(stderr)
            continue
            
        model_metrics = json.loads(result_json_str)
        
        # Add metadata and coordinator metrics
        model_metrics['id'] = config['id']
        model_metrics['name'] = config['name']
        model_metrics['type'] = config['type']
        model_metrics['format'] = config['format']
        model_metrics['file_size_mb'] = file_size_mb
        model_metrics['flops'] = flops
        model_metrics['peak_memory_mb'] = peak_memory_bytes / (1024 * 1024)
        
        aggregated_results.append(model_metrics)
        print(f"    [OK] Acc: {model_metrics['accuracy']*100:.2f}% | Latency: {model_metrics['mean_latency_ms']:.2f} ms | Peak Mem: {model_metrics['peak_memory_mb']:.2f} MB")
        
    # Clean up temp file
    if os.path.exists(temp_list_path):
        os.remove(temp_list_path)
        
    # Save results to output files
    print("\n[3/3] Saving results and generating reports...")
    
    # Save JSON
    with open('benchmark_results.json', 'w') as f:
        json.dump(aggregated_results, f, indent=2)
        
    # Save CSV
    import csv
    csv_fields = [
        'id', 'name', 'type', 'format', 'accuracy', 'precision', 'recall', 'f1_score',
        'file_size_mb', 'flops', 'mean_latency_ms', 'median_latency_ms',
        'throughput_fps', 'peak_memory_mb', 'avg_power_watts', 'total_energy_joules'
    ]
    with open('benchmark_results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction='ignore')
        writer.writeheader()
        for res in aggregated_results:
            writer.writerow(res)
            
    print("  [OK] Results saved to benchmark_results.json and benchmark_results.csv")
    
    # Output markdown report to stdout
    print("\n" + "=" * 100)
    print("SUMMARY BENCHMARK REPORT (sebelum vs sesudah optimasi)")
    print("=" * 100)
    
    # Split by architecture
    for arch_type in ['cnn', 'mobilenet']:
        arch_title = "Basic CNN Model" if arch_type == 'cnn' else "MobileNetV2 Model"
        print(f"\n### {arch_title} Comparison")
        print("| Model Variant | Size (MB) | FLOPs | Accuracy | F1-Score | Latency (ms) | Throughput (FPS) | Peak Memory (MB) | Avg Power (W) | Energy/Infer (J) |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        
        arch_runs = [r for r in aggregated_results if r['type'] == arch_type]
        for run in arch_runs:
            energy_per_image = run['total_energy_joules'] / (num_images_per_class * 3)
            flops_str = f"{run['flops']/1e6:.2f} M" if run['flops'] > 0 else "N/A"
            print(f"| {run['name'].split(' - ')[1].replace(')', '')} | {run['file_size_mb']:.2f} MB | {flops_str} | {run['accuracy']*100:.2f}% | {run['f1_score']:.4f} | {run['mean_latency_ms']:.2f} ms | {run['throughput_fps']:.2f} FPS | {run['peak_memory_mb']:.2f} MB | {run['avg_power_watts']:.2f} W | {energy_per_image:.6f} J |")
            
    print("\n" + "=" * 100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Benchmark cacao disease classification models.")
    parser.add_argument('--run_single', action='store_true', help="Run single model evaluation.")
    parser.add_argument('--model_id', type=str, help="ID of model to run.")
    parser.add_argument('--image_list', type=str, help="Path to temp JSON file containing list of images.")
    parser.add_argument('--num_images', type=int, default=50, help="Number of benchmark images per class (coordinator mode).")
    parser.add_argument('--dataset', type=str, default="cacao_diseases/cacao_photos", help="Dataset directory path.")
    
    args = parser.parse_args()
    
    if args.run_single:
        if not args.model_id or not args.image_list:
            print("Error: --model_id and --image_list are required in --run_single mode.")
            sys.exit(1)
        run_single_model_benchmark(args.model_id, args.image_list)
    else:
        run_coordinator_benchmark(args.num_images, args.dataset)
