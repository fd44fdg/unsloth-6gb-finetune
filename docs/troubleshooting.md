# Troubleshooting Guide

Common issues and solutions when fine-tuning with Unsloth on limited VRAM.

## Issue: CUDA Out of Memory (OOM)

**Symptoms:**
```
RuntimeError: CUDA out of memory. Tried to allocate ... MiB
```

**Solutions:**

1. **Reduce batch size**: Edit `config/training.yaml`:
   ```yaml
   per_device_train_batch_size: 1  # instead of 2
   gradient_accumulation_steps: 8  # increase to maintain effective batch size
   ```

2. **Decrease sequence length**:
   ```yaml
   max_seq_length: 1024  # instead of 2048
   ```

3. **Use gradient checkpointing** (already enabled in train.py):
   ```python
   model.gradient_checkpointing_enable()
   ```

4. **Close other GPU applications** (games, Chrome, etc.)

5. **Try a smaller model**: Qwen2.5-1.5B instead of 7B.

## Issue: bitsandbytes Import Error on Windows

**Error:**
```
ImportError: DLL load failed while importing _bitsandbytes_cuda...
```

**Solution**: Install the Windows-specific wheel:
```bash
pip install https://github.com/bitsandbytes-foundation/bitsandbytes-windows/releases/download/v0.45.0/bitsandbytes-0.45.0-py3-none-win_amd64.whl
```

## Issue: LoRA Weight Loading Fails

**Error:**
```
KeyError: '...' or RuntimeError: size mismatch
```

**Cause**: LoRA config (r, lora_alpha, target_modules) must match exactly between training and inference.

**Solution**:
```python
# Load base model with same config as training
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B",
    max_seq_length=2048,
    load_in_4bit=True,
)
# Then load adapter
model.load_adapter("path/to/adapter")
```

## Issue: xformers Module Not Found

**Error:**
```
ModuleNotFoundError: No module named 'xformers'
```

**Solution**: Install xformers matching your PyTorch version:

```bash
# Check PyTorch version first
python -c "import torch; print(torch.__version__)"

# Then install corresponding xformers, e.g.:
pip install xformers==0.0.28.post3
```

Check https://pypi.org/project/xformers/ for version compatibility.

## Issue: Slow Training Despite Unsloth

**Possible Causes:**

1. **Gradient checkpointing disabled**: Ensure `use_gradient_checkpointing=True` in PEFT config.
2. **Small batch size with no accumulation**: Increase `gradient_accumulation_steps`.
3. **Data loading bottleneck**: Set `dataset_num_proc` to number of CPU cores.
4. **Model too large for GPU**: Switch to 4-bit or use a smaller base model.

## Issue: GPU Not Fully Utilized

Check with `nvidia-smi`. If GPU utilization is low (<80%):

1. **Increase batch size** if possible (within VRAM limits)
2. **Reduce Python overhead**: Avoid printing in training loop
3. **Use Unsloth's optimized kernels** (already in FastLanguageModel)

## Performance Tips

- **Use 4-bit quantization** for 6GB GPUs - it's the only way to fit 7B models
- **Set `dtype=None`** in FastLanguageModel to auto-select the best precision
- **Use `optim="paged_adamw_8bit"`** to save additional VRAM
- **Keep `max_seq_length` as low as possible** for your task

## Still Stuck?

- Check the Unsloth GitHub Issues: https://github.com/unslothai/unsloth/issues
- Review the official Unsloth documentation
- Open an issue in this repository with:
  - GPU model and VRAM
  - CUDA version (`nvcc --version`)
  - Full error traceback
  - Your config file
