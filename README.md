# llm-finetuning

Local inference and fine-tuning pipeline for [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct).

## Requirements

- Python 3.11 or 3.12
- [uv](https://docs.astral.sh/uv/) (installs dependencies and manages the virtual environment)
- NVIDIA GPU with CUDA (PyTorch is installed from the CUDA 12.8 index)

## Setup

```powershell
uv sync
```

To check that PyTorch can see the GPU:

```powershell
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Running inference

Run these commands from the project root, because the default config path `configs/inference.yaml` is relative to it.

Single prompt (the quickest smoke test):

```powershell
uv run python -m llm_finetuning.infer --prompt "Write a quicksort in Python"
```

Interactive chat:

```powershell
uv run python -m llm_finetuning.infer
```

In chat, `/reset` clears the history and `/exit` (or Ctrl+C) quits.

### Options

| Flag | Description |
|---|---|
| `--precision {fp16,bf16,4bit,8bit}` | Overrides the precision set in the config. `fp16` uses about 3.1 GB of VRAM; `4bit` about 1.2 GB. |
| `--adapter PATH` | Loads a LoRA adapter produced by fine-tuning. |
| `--config PATH` | Uses a different config file (default: `configs/inference.yaml`). |

Example:

```powershell
uv run python -m llm_finetuning.infer --precision 4bit --prompt "Explain Python decorators"
```

### What to expect

- The first run downloads the model (about 3 GB) to `~/.cache/huggingface`. Later runs load it from there.
- Startup should print a `GPU: ...` line. If it prints `WARNING: CUDA not available` instead, check your CUDA and PyTorch setup.
- Each reply ends with a tokens-per-second line, which you can use to compare precisions.

## Configuration

`configs/inference.yaml` sets the model ID, precision, an optional LoRA adapter path, the system prompt and the generation parameters (temperature, top_p, max_new_tokens and others).

## uv quick reference

| Command | What it does |
|---|---|
| `uv run <cmd>` | Runs a command inside the project's environment |
| `uv add <pkg>` | Adds a dependency and installs it |
| `uv remove <pkg>` | Removes a dependency |
| `uv sync` | Makes `.venv` match `uv.lock` exactly |
