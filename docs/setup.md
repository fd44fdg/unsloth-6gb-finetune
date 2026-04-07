# Detailed Setup Guide

This guide covers setting up the development environment for fine-tuning LLMs with Unsloth.

## Prerequisites

- **OS**: Ubuntu 20.04+ or Windows 11 (WSL2 recommended)
- **GPU**: NVIDIA GPU with at least 6GB VRAM (RTX 2060 or better)
- **CUDA**: 11.8 or 12.x with compatible driver
- **Python**: 3.10 or 3.11

## Installation Steps

### 1. Install PyTorch

```bash
# CUDA 12.1 (recommended for RTX 30/40 series)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 (for older GPUs)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. Install Unsloth

```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
```

### 3. Install Dependencies

```bash
pip install --no-deps trl peft accelerate bitsandbytes xformers
pip install -r requirements.txt
```

## Windows-Specific Issues

### bitsandbytes Installation

On Windows, bitsandbytes may fail to install via pip. Use the pre-compiled wheel:

```bash
pip install https://github.com/bitsandbytes-foundation/bitsandbytes-windows/releases/download/v0.45.0/bitsandbytes-0.45.0-py3-none-win_amd64.whl
```

If the above link is outdated, check the latest release at:
https://github.com/bitsandbytes-foundation/bitsandbytes-windows/releases

### xformers Compatibility

xformers must match your PyTorch version exactly:

```bash
python -c "import torch; print(torch.__version__)"
# Install the corresponding xformers version from PyPI
```

## Verify Installation

Run a quick test to ensure everything works:

```bash
python -c "from unsloth import FastLanguageModel; print('Unsloth loaded successfully')"
```

If you see no errors, you're ready to start training!
