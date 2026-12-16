"""Run Qwen2.5-Coder locally.

Usage:
    uv run python -m llm_finetuning.infer --prompt "Write a quicksort in Python"
    uv run python -m llm_finetuning.infer            # interactive chat
"""

import argparse
import json
import time
from threading import Thread

import torch
from transformers import TextIteratorStreamer

from llm_finetuning.model import load_config, load_model


def generate(model, tokenizer, messages: list[dict], gen_cfg: dict, stream: bool = True, tools: list | None = None) -> str:
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**inputs, **gen_cfg, streamer=streamer, pad_token_id=tokenizer.eos_token_id)
    thread = Thread(target=model.generate, kwargs=kwargs)

    start = time.perf_counter()
    thread.start()
    chunks = []
    for chunk in streamer:
        chunks.append(chunk)
        if stream:
            print(chunk, end="", flush=True)
    thread.join()
    elapsed = time.perf_counter() - start

    output = "".join(chunks)
    n_tokens = len(tokenizer(output)["input_ids"])
    print(f"\n\n[{n_tokens} tokens in {elapsed:.1f}s, {n_tokens / elapsed:.1f} tok/s]")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--prompt", help="Single prompt; omit for interactive chat")
    parser.add_argument("--precision", choices=["fp16", "bf16", "4bit", "8bit"], help="Override config precision")
    parser.add_argument("--adapter", help="Override config adapter_path (LoRA)")
    parser.add_argument("--tools", help="JSON file with a list of OpenAI-style tool definitions")
    args = parser.parse_args()

    cfg = load_config(args.config)
    precision = args.precision or cfg.get("precision", "fp16")
    adapter = args.adapter or cfg.get("adapter_path")

    print(f"Loading {cfg['model_id']} ({precision}){' + adapter ' + adapter if adapter else ''}...")
    model, tokenizer = load_model(cfg["model_id"], precision, cfg.get("device_map", "auto"), adapter)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    else:
        print("WARNING: CUDA not available, running on CPU")

    gen_cfg = cfg["generation"]
    tools = None
    if args.tools:
        with open(args.tools, encoding="utf-8") as f:
            tools = json.load(f)
        print(f"Tools: {', '.join(t['function']['name'] for t in tools)}")
    # With tools, use the chat template's default system prompt to match xLAM training data
    base = [] if tools else [{"role": "system", "content": cfg["system_prompt"]}]

    if args.prompt:
        generate(model, tokenizer, base + [{"role": "user", "content": args.prompt}], gen_cfg, tools=tools)
        return

    print("Interactive chat. Commands: /reset clears history, /exit quits.\n")
    history = list(base)
    while True:
        try:
            user = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/reset":
            history = list(base)
            print("History cleared.")
            continue
        history.append({"role": "user", "content": user})
        reply = generate(model, tokenizer, history, gen_cfg, tools=tools)
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
