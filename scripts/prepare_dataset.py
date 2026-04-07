#!/usr/bin/env python3
"""
Dataset preparation script for Unsloth fine-tuning.
Converts various dataset formats to Alpaca-style JSON.
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict
import datasets

def alpaca_format(instruction: str, input_text: str = "", output: str = "") -> Dict:
    """Convert to Alpaca instruction format."""
    return {
        "instruction": instruction.strip(),
        "input": input_text.strip(),
        "output": output.strip()
    }

def convert_huggingface_dataset(dataset_name: str, split: str = "train") -> List[Dict]:
    """Load and convert a HuggingFace dataset to Alpaca format."""
    ds = datasets.load_dataset(dataset_name, split=split)
    converted = []

    for item in ds:
        # Adapt based on dataset structure
        # Example foralpaca or oasst-style datasets
        if "instruction" in item and "output" in item:
            converted.append(alpaca_format(
                instruction=item["instruction"],
                input_text=item.get("input", ""),
                output=item["output"]
            ))
        elif "text" in item:
            # For raw text datasets, you may need custom parsing
            converted.append({"text": item["text"]})
        else:
            # Add more converters as needed
            pass

    return converted

def save_dataset(data: List[Dict], output_path: Path):
    """Save dataset as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved {len(data)} examples to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Prepare training dataset")
    parser.add_argument("--input", type=str, help="Input JSON file or HuggingFace dataset name")
    parser.add_argument("--output", type=str, default="./data/train.json", help="Output path")
    parser.add_argument("--hf", action="store_true", help="Treat input as HuggingFace dataset")
    args = parser.parse_args()

    if args.hf and args.input:
        data = convert_huggingface_dataset(args.input)
    elif args.input:
        # Load local JSON
        with open(args.input, "r", encoding="utf-8") as f:
            raw = json.load(f)
        data = raw if isinstance(raw, list) else [raw]
    else:
        # Generate sample dataset for demo
        print("⚠️ No input provided, generating sample dataset...")
        data = [
            alpaca_format(
                instruction="解释一下什么是机器学习",
                output="机器学习是人工智能的一个分支，它使计算机能够在没有明确编程的情况下从数据中学习。"
            ),
            alpaca_format(
                instruction="用 Python 写一个快速排序",
                output="```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n```"
            ),
            alpaca_format(
                instruction="解释 LoRA 的工作原理",
                output="LoRA (Low-Rank Adaptation) 通过在预训练模型的权重矩阵旁边添加低秩矩阵来适应模型，而不是更新完整的权重。这大大减少了可训练参数的数量。"
            )
        ]

    save_dataset(data, Path(args.output))

if __name__ == "__main__":
    main()
