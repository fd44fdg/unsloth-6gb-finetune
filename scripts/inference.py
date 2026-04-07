#!/usr/bin/env python3
"""
Inference script for fine-tuned model.
Supports both adapter and full model merging.
"""

import argparse
import torch
from unsloth import FastLanguageModel
from transformers import TextStreamer

def load_finetuned_model(model_path: str, base_model_name: str = None, use_4bit: bool = True):
    """Load the fine-tuned model with adapters."""
    if base_model_name is None:
        # Try to infer from adapter config
        base_model_name = "unsloth/Qwen2.5-7B"  # default

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=2048,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        load_in_4bit=use_4bit,
    )

    # Load LoRA adapters
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, model_path)
    model.eval()

    return model, tokenizer

def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 512, temperature: float = 0.7):
    """Generate response with streaming output."""
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    print("🤖 Generating response...\n")
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            streamer=streamer,
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response

def chat_loop(model, tokenizer):
    """Interactive chat loop."""
    print("\n" + "="*60)
    print("🤖 Chat mode enabled. Type 'quit' to exit.")
    print("="*60 + "\n")

    while True:
        user_input = input("\n👤 You: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            print("👋 Bye!")
            break

        # Alpaca-style prompt format
        prompt = f"### Instruction:\n{user_input}\n\n### Response:\n"
        print("\n🤖 Assistant: ", end="", flush=True)
        generate_response(model, tokenizer, prompt, max_new_tokens=512, temperature=0.7)

def main():
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to LoRA adapter checkpoint")
    parser.add_argument("--base-model", type=str, help="Base model name (if different from default)")
    parser.add_argument("--prompt", type=str, help="Single prompt for generation")
    parser.add_argument("--no-4bit", action="store_true", help="Load model in full precision (more VRAM)")
    args = parser.parse_args()

    print("🔄 Loading model...")
    model, tokenizer = load_finetuned_model(
        model_path=args.checkpoint,
        base_model_name=args.base_model,
        use_4bit=not args.no_4bit
    )

    if args.prompt:
        prompt = f"### Instruction:\n{args.prompt}\n\n### Response:\n"
        response = generate_response(model, tokenizer, prompt)
        print(f"\n\n📝 Full response:\n{response}")
    else:
        chat_loop(model, tokenizer)

if __name__ == "__main__":
    main()
