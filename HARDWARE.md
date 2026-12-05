
# Hardware and Software Environment

This file documents the hardware and software configuration used for the Swedish grammaticality scoring experiments.

## Hardware

| Component | Specification |
|---|---|
| Operating System | Windows 10 Home |
| OS Build | 26300 |
| CPU | AMD Ryzen 5 5600X 6-Core Processor |
| Physical CPU Cores | 6 |
| Logical Processors | 12 |
| RAM | 15.89 GB |
| GPU | NVIDIA GeForce RTX 5060 |
| GPU Memory | 8 GB |
| NVIDIA Driver Version | 621.14 |
| CUDA Driver Version (reported by NVIDIA-SMI) | 13.5 |
| GPU Driver Model | WDDM |

## Software Environment

| Component | Version |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.15.0+cpu |
| Transformers | 5.25.1 |
| Scikit-learn | 1.9.1 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |

## GPU Acceleration

An NVIDIA GeForce RTX 5060 is available in the system. However, the installed PyTorch version is a CPU-only build.

CUDA availability in PyTorch was checked using `torch.cuda.is_available()`, which returned `False`.

Consequently, PyTorch-based model operations use CPU execution in this environment, unless another computational backend is explicitly configured.

## Experimental Configuration

| Component | Configuration |
|---|---|
| Language Model | AI-Sweden-Models/ModernBERT-large |
| Embedding Extraction | Frozen transformer encoder |
| Pooling | Attention-mask-aware mean pooling |
| Regression Model | Support Vector Regression |
| Kernel | RBF |
| Feature Scaling | StandardScaler |
| SVR C | 1.0 |
| Random Seed | 42 |
