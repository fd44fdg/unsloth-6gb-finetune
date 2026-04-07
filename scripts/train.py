#!/usr/bin/env python3
"""
Training script using Unsloth + PEFT (LoRA).
Optimized for low VRAM GPUs (6GB).
"""

import os
import yaml
import torch
from unsloth import FastLanguageModel
from transformers import TrainingArguments
from trl import SFTTrainer
from datasets import load_dataset

def load_model_and_tokenizer(model_name: str, max_seq_length: int, load_in_4bit: bool = True):
    """Load model with 4-bit quantization for memory efficiency."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        load_in_4bit=load_in_4bit,
        # FastLanguageModel specific: faster training
        fix_tokenizer=False,
    )
    return model, tokenizer

def add_lora_adapters(model, r: int = 16, lora_alpha: int = 32, target_modules: list = None):
    """Add LoRA adapters to the model."""
    from peft import LoraConfig, get_peft_model

    if target_modules is None:
        # Default: all linear layers
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model

def formatting_prompts_func(examples, tokenizer):
    """Format examples for instruction tuning."""
    instructions = examples["instruction"]
    inputs = examples.get("input", [""] * len(instructions))
    outputs = examples["output"]

    texts = []
    for instruction, input_text, output in zip(instructions, inputs, outputs):
        # Alpaca-style prompt format
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
        texts.append(prompt)

    # Tokenize
    tokenized = tokenizer(texts, truncation=True, padding=False, return_length=True)
    return {"text": texts, "input_ids": tokenized["input_ids"]}

def train(config_path: str):
    """Main training function."""
    # Load config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Model & Tokenizer
    print("🔄 Loading model...")
    model, tokenizer = load_model_and_tokenizer(
        model_name=config["model_name"],
        max_seq_length=config["max_seq_length"],
        load_in_4bit=config["load_in_4bit"]
    )

    # Add LoRA
    print("🔧 Adding LoRA adapters...")
    model = add_lora_adapters(
        model,
        r=config["r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["target_modules"]
    )

    # Dataset
    print("📊 Loading dataset...")
    train_file = config.get("train_file", "./data/train.json")
    dataset = load_dataset("json", data_files=train_file, split="train")

    # Formatting function returning raw text (SFTTrainer will tokenize)
    def formatting_func(example):
        return formatting_prompts_func(example, tokenizer)["text"][0]

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.get("output_dir", "./outputs"),
        num_train_epochs=config.get("num_train_epochs", 3),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        optim=config.get("optim", "paged_adamw_8bit"),
        learning_rate=config.get("learning_rate", 2e-4),
        fp16=config.get("fp16", True),
        logging_steps=config.get("logging_steps", 10),
        save_steps=config.get("save_steps", 500),
        eval_steps=config.get("eval_steps", 100) if config.get("val_file") else None,
        save_total_limit=config.get("save_total_limit", 3),
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        report_to="none",  # Change to "wandb" if you want logging
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        formatting_func=formatting_func,
        max_seq_length=config["max_seq_length"],
        args=training_args,
    )

    # Train
    print("🚀 Starting training...")
    trainer.train()

    # Save adapter
    print("💾 Saving adapter...")
    trainer.save_model(f"{config.get('output_dir', './outputs')}/final")
    tokenizer.save_pretrained(f"{config.get('output_dir', './outputs')}/final")

    print("✅ Training complete!")

if __name__ == "__main__":
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/training.yaml"
    train(config_path)
