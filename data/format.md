# Dataset Format Specification

This project uses the Alpaca instruction format for training data.

## Format

Each training example should be a JSON object with the following fields:

```json
{
  "instruction": "What is the capital of France?",
  "input": "",
  "output": "The capital of France is Paris."
}
```

## Fields

- `instruction`: The task or question to be performed
- `input`: Optional context or input data (use empty string if not needed)
- `output`: The desired response or completion

## Dataset File

Your dataset should be a JSON file (`.json` or `.jsonl`) containing an array of examples:

```json
[
  {
    "instruction": "...",
    "input": "...",
    "output": "..."
  },
  ...
]
```

Or JSONL (one example per line):

```json
{"instruction": "...", "input": "...", "output": "..."}
{"instruction": "...", "input": "...", "output": "..."}
```

## Example

See `sample_dataset.json` for a minimal working example.
