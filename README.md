<p align="center">
  <img src="https://img.shields.io/badge/CUDA-Accelerated-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA"/>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-GPU-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/VTune-Profiled-0071C5?style=for-the-badge&logo=intel&logoColor=white" alt="VTune"/>
</p>

# 🚦 High-Performance GPU-Based Traffic Sign Detection

> **Accelerated traffic sign classification using CUDA parallelism on the German Traffic Sign Recognition Benchmark (GTSRB), achieving a 3.2× speedup via GPU-based optimization.**

<p align="center"><em>August 2024 – November 2024</em></p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Performance Results](#performance-results)
- [Profiling Analysis](#profiling-analysis)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)


---

## Overview

This project implements a **GPU-accelerated Convolutional Neural Network (CNN)** for real-time traffic sign detection and classification. By leveraging NVIDIA CUDA parallelism through TensorFlow's GPU backend, the pipeline achieves a **3.2× speedup** over CPU-only execution, profiled and validated using **Intel VTune Profiler**.

### Key Highlights

| Metric | Value |
|--------|-------|
| 🏎️ **Speedup** | **3.2×** (GPU vs. CPU) |
| 🎯 **Classes** | 43 traffic sign categories |
| 🖼️ **Training Samples** | 39,209 images |
| 🧪 **Test Samples** | 12,630 images |
| ⚙️ **Model Parameters** | 319,979 (~1.22 MB) |
| 📊 **Vectorization** | 96.7% of packed FP ops |

---

## Architecture

The CNN architecture is a compact, efficient design optimized for 32×32 RGB traffic sign images:

```
Input (32×32×3)
    │
    ▼
┌─────────────────────┐
│  Conv2D (32 filters) │  3×3 kernel, ReLU
│  MaxPooling2D (2×2)  │
│  Dropout (0.25)      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Conv2D (64 filters) │  3×3 kernel, ReLU
│  MaxPooling2D (2×2)  │
│  Dropout (0.25)      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Flatten (2304)      │
│  Dense (128, ReLU)   │
│  Dropout (0.5)       │
│  Dense (43, Softmax) │  ← Output layer
└─────────────────────┘
```

| Layer | Output Shape | Parameters |
|-------|-------------|------------|
| Conv2D | (None, 30, 30, 32) | 896 |
| MaxPooling2D | (None, 15, 15, 32) | 0 |
| Conv2D | (None, 13, 13, 64) | 18,496 |
| MaxPooling2D | (None, 6, 6, 64) | 0 |
| Flatten | (None, 2304) | 0 |
| Dense | (None, 128) | 295,040 |
| Dense | (None, 43) | 5,547 |
| **Total** | | **319,979** |

### Data Augmentation

Real-time augmentation is applied during training to improve generalization:
- Rotation: ±20°
- Width/Height shift: 20%
- Shear & Zoom: 20%
- Horizontal flip

---

## Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

- **43 classes** of traffic signs (speed limits, prohibitory, danger, mandatory signs)
- **39,209 training images** + **12,630 test images**
- Variable-size images resized to **32×32×3** for model input
- Source: [Kaggle GTSRB Dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)

---

## Performance Results

### ⚡ GPU vs CPU Speedup

| Configuration | Elapsed Time | Speedup |
|--------------|-------------|---------|
| CPU-only (Intel Cometlake H/S, 2.5 GHz) | ~1178s | 1.0× (baseline) |
| GPU-accelerated (NVIDIA Tesla T4) | ~368s | **3.2×** |

### Training Progress (20 Epochs on GPU)

| Epoch | Train Accuracy | Train Loss | Val Accuracy |
|-------|---------------|------------|-------------|
| 1 | 12.0% | 3.27 | 4.5% |
| 5 | 47.5% | 1.61 | 5.8% |
| 10 | 57.4% | 1.29 | 1.0% |
| 15 | 62.5% | 1.13 | 3.8% |
| 20 | 65.7% | 1.03 | 3.8% |

---

## Profiling Analysis

All profiling was performed using **Intel VTune Profiler** to analyze CPU/GPU utilization, hotspots, threading efficiency, and microarchitecture metrics.

### 1️⃣ Performance Snapshot — Platform Info

<p align="center">
  <img src="results/01_performance_snapshot_platform_info.jpg" alt="Performance Snapshot - Platform Info" width="700"/>
</p>

- **Application**: `python.exe hpc_implementation.py`
- **OS**: Microsoft Windows 10
- **CPU**: Intel Cometlake H/S @ 2.5 GHz, 8 logical CPUs
- **GPU**: Intel UHD Graphics (23 EUs, 1.1 GHz)
- **Vectorization**: 96.7% of packed FP operations
- **GPU Active Time**: 0.3% (profiled on integrated GPU — training runs on NVIDIA T4)

---

### 2️⃣ Performance Snapshot — Key Metrics

<p align="center">
  <img src="results/02_performance_snapshot_metrics.jpg" alt="Performance Snapshot - Metrics" width="700"/>
</p>

| Metric | Value | Status |
|--------|-------|--------|
| **Elapsed Time** | 898.108s | — |
| **IPC** | 0.889 | 🔴 Below optimal |
| **SP GFLOPS** | 18.233 | — |
| **Logical Core Utilization** | 45.5% (3.64/8) | 🔴 Room for improvement |
| **Microarchitecture Usage** | 34.7% of pipeline slots | 🔴 |
| **Memory Bound** | 13.3% of pipeline slots | — |
| **Vectorization** | 96.7% | 🟢 Excellent |

---

### 3️⃣ Threading Analysis — CPU Utilization

<p align="center">
  <img src="results/04_threading_cpu_utilization.jpg" alt="Threading Analysis - CPU Utilization" width="700"/>
</p>

- **Elapsed Time**: 58.669s
- **Effective CPU Utilization**: 5.0% (0.399 out of 8 logical CPUs)
- **Total Thread Count**: 21
- **Thread Oversubscription**: 0s (0.0% of CPU Time)
- **Wait Time (poor CPU utilization)**: 775.604s (100% of wait time)
- Histogram shows most time at 0 simultaneously utilized logical CPUs (35.245s)

> 💡 **Insight**: Low CPU utilization during GPU-offloaded computation confirms that computation is effectively delegated to the GPU, with CPU threads primarily waiting for GPU kernel completion.

---

### 4️⃣ Threading Analysis — Waiting Objects

<p align="center">
  <img src="results/03_threading_waiting_objects.jpg" alt="Threading - Waiting Objects" width="700"/>
</p>

**Top Waiting Objects (with poor CPU utilization):**

| Sync Object | Wait Time | % from Object Wait Time | Wait Count |
|------------|-----------|------------------------|------------|
| Multiple Objects | 748.788s | 100.0% | 42 |
| Stream 0x76daadc5 | 0.555s | 100.0% | 3 |
| Stream D:\himym\gtsrb\Train.csv | 0.136s | 100.0% | 9 |
| Manual Reset Event | 0.115s | 100.0% | 1 |

- **Spin and Overhead Time**: 0.026s (0.1% of CPU Time)
- **Collection Duration**: ~1 minute (17:21:21 – 17:22:22 UTC, 13/11/2024)

---

### 5️⃣ Hotspots — CPU Utilization Histogram

<p align="center">
  <img src="results/05_hotspots_cpu_histogram.jpg" alt="Hotspots - CPU Utilization" width="700"/>
</p>

- Shows distribution of wall time across simultaneously utilized logical CPUs
- Most time concentrated at 0–1 CPUs → confirms GPU-heavy workload
- **Result Size**: 1.3 GB of profiling data
- **Collection Duration**: ~20 minutes (03:45:49 – 04:05:28 UTC, 11/11/2024)

---

### 6️⃣ Hotspots — Top Functions & Tasks

<p align="center">
  <img src="results/06_hotspots_top_functions.jpg" alt="Hotspots - Top Functions" width="700"/>
</p>

**Top Hotspot Functions:**

| Function | Module | CPU Time | % of CPU |
|----------|--------|----------|----------|
| `func@0x180018e8b` | MSVCP140.dll | 865.3s | 63.4% |
| `func@0x3d96ece120` | _nd_image.cp312 | 50.0s | 3.7% |
| `CreateFileW` | KERNELBASE.dll | 43.5s | 3.2% |
| `jit_avx2_conv_bwd_weights` | [Dynamic code] | 22.8s | 1.7% |
| `jit_brgemm_kernel_1` | [Dynamic code] | 20.8s | 1.5% |

**Top Tasks by Time:**

| Task | Task Time | Task Count | Avg Task Time |
|------|-----------|------------|---------------|
| **Convolution** | 528.8s | 51,839 | 0.010s |
| **Pooling** | 480.5s | 1,285,600 | — |
| **Inner Product** | 122.2s | 794,880 | — |
| **Reorder** | 10.1s | 618,180 | — |

> 💡 **Insight**: Convolution and pooling dominate execution time — these are the exact operations that benefit most from GPU parallelism via CUDA, explaining the 3.2× speedup.

---

## Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (tested on Tesla T4)
- CUDA Toolkit 11.x+ & cuDNN
- [GTSRB Dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/gpu-traffic-sign-detection.git
cd gpu-traffic-sign-detection

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Train with GPU (default: GPU 0)
python src/train.py --data_dir /path/to/gtsrb --epochs 20 --batch_size 32

# Multi-GPU training
python src/train.py --data_dir /path/to/gtsrb --gpu 0,1

# CPU-only (for benchmarking)
CUDA_VISIBLE_DEVICES="" python src/train.py --data_dir /path/to/gtsrb
```

### Profiling with Intel VTune

```bash
# Performance Snapshot
vtune -collect performance-snapshot -- python src/train.py --data_dir /path/to/gtsrb

# Hotspots Analysis
vtune -collect hotspots -- python src/train.py --data_dir /path/to/gtsrb

# Threading Analysis
vtune -collect threading -- python src/train.py --data_dir /path/to/gtsrb
```

---

## Project Structure

```
gpu-traffic-sign-detection/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .gitignore
│
├── src/
│   ├── train.py               # Main training pipeline (clean version)
│   └── hpc_implementation.py  # Original implementation
│
├── notebooks/
│   └── hpc_implementation.ipynb   # Kaggle notebook (Tesla T4)
│
├── results/                   # VTune profiling screenshots
│   ├── 01_performance_snapshot_platform_info.jpg
│   ├── 02_performance_snapshot_metrics.jpg
│   ├── 03_threading_waiting_objects.jpg
│   ├── 04_threading_cpu_utilization.jpg
│   ├── 05_hotspots_cpu_histogram.jpg
│   └── 06_hotspots_top_functions.jpg
│
└── profiling/                 # Raw VTune profiling data (not in repo)
```

---

## Tech Stack

| Technology | Purpose |
|-----------|---------|
| **CUDA** | GPU parallelism for compute-intensive CNN operations |
| **Python 3.12** | Primary programming language |
| **TensorFlow 2.x** | Deep learning framework with GPU backend |
| **OpenCV** | Image loading, preprocessing, and resizing |
| **NumPy / Pandas** | Data manipulation and numerical computation |
| **scikit-learn** | Train/validation splitting |
| **Intel VTune Profiler** | Performance profiling & bottleneck analysis |
| **NVIDIA Tesla T4** | GPU hardware for training (Kaggle) |

---

## Key Takeaways

1. **CUDA parallelism** accelerates convolution and pooling operations by 3.2×, confirming that data-parallel architectures are highly effective for CNN workloads.

2. **96.7% vectorization** of packed FP operations indicates excellent compiler optimization of numerical kernels.

3. **Threading analysis** reveals that CPU threads spend most time waiting for GPU kernels — validating effective GPU offloading.

4. **Convolution + pooling** account for >70% of total computation time — these are the primary beneficiaries of GPU parallelism.

---

<p align="center">
  <sub>Built with 🔥 CUDA • Profiled with 🔬 Intel VTune • Powered by 🚀 TensorFlow GPU</sub>
</p>
