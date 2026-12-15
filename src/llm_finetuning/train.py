"""QLoRA fine-tuning on a chat-format JSONL dataset.

Each line: {"messages": [{"role": ..., "content": ...}, ...]}
Loss is computed on the final assistant turn only.

    uv run python -m llm_finetuning.train
"""

import argparse
import json

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments

from llm_finetuning.model import load_config, load_model


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(example: dict, tokenizer, max_len: int) -> dict:
    messages = example["messages"]
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    input_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    return {"input_ids": input_ids, "labels": labels[:max_len]}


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
    args = parser.parse_args()
    cfg = load_config(args.config)

    model, tokenizer = load_model(cfg["model_id"], precision="4bit")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"])
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
    model.print_trainable_parameters()

    max_len = cfg["max_seq_len"]
    train_ds = [tokenize(ex, tokenizer, max_len) for ex in load_jsonl(cfg["train_file"])]
    eval_ds = [tokenize(ex, tokenizer, max_len) for ex in load_jsonl(cfg["eval_file"])] if cfg.get("eval_file") else None
    print(f"Train examples: {len(train_ds)}, eval examples: {len(eval_ds or [])}")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=cfg["output_dir"], remove_unused_columns=False, **cfg["training"]),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    trainer.train()

    model.save_pretrained(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"Saved LoRA adapter to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
