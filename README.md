# Unsloth 6GB Finetune Project

**Fine-tune LLMs on Consumer GPUs with Limited VRAM**

[中文说明](#中文说明)

## Overview

This project demonstrates how to fine-tune large language models (7B-13B parameters) on consumer-grade GPUs with only 6GB VRAM using Unsloth, 4-bit quantization, and PEFT/LoRA.

**Key Achievement:**
- **Hardware:** RTX 2060 (6GB VRAM)
- **Model:** Qwen2.5-7B
- **VRAM Usage:** Reduced from 14GB → ~5GB (64% savings)
- **Techniques:** 4-bit NF4 quantization + LoRA + gradient checkpointing

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare your dataset (see data/format.md)
python scripts/prepare_dataset.py

# 3. Start training
python scripts/train.py --config config/training.yaml

# 4. Test inference
python scripts/inference.py --checkpoint outputs/checkpoint-final
```

## Project Structure

```
unsloth-6gb-finetune/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── config/
│   └── training.yaml      # Training hyperparameters
├── scripts/
│   ├── prepare_dataset.py # Data preprocessing
│   ├── train.py           # Training script (Unsloth + PEFT)
│   └── inference.py       # Inference & evaluation
├── data/
│   ├── sample_dataset.json # Example dataset (Alpaca format)
│   └── format.md           # Dataset format specification
├── docs/
│   ├── setup.md           # Detailed setup guide
│   └── troubleshooting.md # Common issues & solutions
└── notebooks/
    └── training_demo.ipynb # Interactive Colab demo
```

## Technical Details

### VRAM Optimization Techniques

| Technique | Purpose | VRAM Saved |
|-----------|---------|------------|
| 4-bit NF4 quantization | Reduce model weight precision | ~8GB |
| LoRA (r=16, alpha=32) | Only train small adapter matrices | ~0.5GB |
| Gradient checkpointing | Trade compute for memory | ~2GB |
| Batch size=1 | Avoid OOM on small GPU | Variable |

### Training Configuration

```yaml
# config/training.yaml
model_name: "unsloth/Qwen2.5-7B"
max_seq_length: 2048
load_in_4bit: true
r: 16  # LoRA rank
lora_alpha: 32
target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
optim: "paged_adamw_8bit"
learning_rate: 2e-4
num_train_epochs: 3
per_device_train_batch_size: 1
gradient_accumulation_steps: 4
```

## Performance

| Metric | Value |
|--------|-------|
| Training time (3 epochs) | ~8 hours (RTX 2060) |
| Peak VRAM usage | ~5.2GB |
| Final loss | ~0.35 (adapter) |
| Inference speed | ~15 tokens/sec |

## Requirements

```
torch>=2.0.0
unsloth
transformers>=4.40.0
peft>=0.8.0
bitsandbytes>=0.41.0
accelerate
datasets
```

## License

MIT

## Author

**罗茂银 (Luo Maoyin)**
- Email: q2511622309@outlook.com
- GitHub: [your-username]
- Blog: [your-blog-url]

---

# 中文说明

## 项目概述

本项目展示了如何在仅 6GB 显存的消费级显卡上微调大型语言模型。

**核心成果:**
- **硬件环境**：RTX 2060 6GB 显卡
- **模型规模**：Qwen2.5-7B (7B 参数)
- **显存优化**：从 14GB 压缩至约 5GB，节省 64%
- **关键技术**：4-bit NF4 量化 + LoRA + 梯度检查点

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据集（参考 data/format.md）
python scripts/prepare_dataset.py

# 3. 开始训练
python scripts/train.py --config config/training.yaml

# 4. 推理测试
python scripts/inference.py --checkpoint outputs/checkpoint-final
```

## 技术要点

### 显存优化技术栈

| 技术 | 作用 | 显存节省 |
|------|------|----------|
| 4-bit NF4 量化 | 权重精度降至 4bit | ~8GB |
| LoRA (r=16) | 仅训练适配器矩阵 | ~0.5GB |
| 梯度检查点 | 用计算换显存 | ~2GB |
| 小批次训练 | 避免 OOM | 视情况而定 |

### 训练配置

完整配置见 `config/training.yaml`，核心参数：
- LoRA rank: 16, alpha: 32
- 序列长度: 2048
- 优化器: paged_adamw_8bit
- 学习率: 2e-4
- 梯度累积: 4步

## 性能指标

| 指标 | 数值 |
|------|------|
| 训练时长 (3轮) | 约 8 小时 |
| 峰值显存 | 5.2GB |
| 最终 loss | 0.35 左右 |
| 推理速度 | 15 tokens/秒 |

## 踩坑记录

详见 `docs/troubleshooting.md`，包括：
1. Windows 下 bitsandbytes 兼容问题
2. Unsloth 加速与精度权衡
3. LoRA 权重合并与导出
4. GGUF 格式转换与 Ollama 部署

---

**如果这个项目对你有帮助，欢迎给我一个 Star ⭐**
