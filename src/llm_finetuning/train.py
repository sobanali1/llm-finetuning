"""QLoRA fine-tuning on a chat-format JSONL dataset.

Each line: {"messages": [{"role": ..., "content": ...}, ...], "tools": [...] (optional)}
Loss is computed on the final assistant turn only.

    uv run python -m llm_finetuning.train
    uv run python -m llm_finetuning.train --config configs/train_xlam.yaml [--resume]
"""

import argparse
import json
import os
import sys

# Reduce CUDA memory fragmentation from variable-length batches (not supported on Windows)
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments

from llm_finetuning.model import load_config, load_model


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(example: dict, tokenizer, max_len: int) -> dict | None:
    """Tokenize one example; returns None if it is too long (dropped rather than truncated)."""
    messages, tools = example["messages"], example.get("tools")
    prompt = tokenizer.apply_chat_template(messages[:-1], tools=tools, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    input_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if len(input_ids) > max_len or input_ids[: len(prompt_ids)] != prompt_ids:
        return None
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    return {"input_ids": input_ids, "labels": labels}


def build_dataset(path: str, tokenizer, max_len: int, limit: int | None = None) -> list[dict]:
    rows = load_jsonl(path)[:limit]
    out = [t for t in (tokenize(ex, tokenizer, max_len) for ex in rows) if t is not None]
    if len(out) < len(rows):
        print(f"WARNING: dropped {len(rows) - len(out)}/{len(rows)} examples from {path} (too long or bad prompt prefix)")
    return out


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        width = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, mask = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in output_dir")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # 4bit = QLoRA (fits 4GB GPUs); fp16 = plain LoRA on a frozen fp16 base (faster when VRAM allows)
    precision = cfg.get("precision", "4bit")
    model, tokenizer = load_model(cfg["model_id"], precision=precision)
    if precision in ("4bit", "8bit"):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"])
    elif cfg["training"].get("gradient_checkpointing"):
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
    model.print_trainable_parameters()

    max_len = cfg["max_seq_len"]
    train_ds = build_dataset(cfg["train_file"], tokenizer, max_len)
    eval_ds = build_dataset(cfg["eval_file"], tokenizer, max_len, cfg.get("max_eval_samples")) if cfg.get("eval_file") else None
    print(f"Train examples: {len(train_ds)}, eval examples: {len(eval_ds or [])}")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=cfg["output_dir"], remove_unused_columns=False, **cfg["training"]),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    trainer.train(resume_from_checkpoint=True if args.resume else None)

    model.save_pretrained(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"Saved LoRA adapter to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
