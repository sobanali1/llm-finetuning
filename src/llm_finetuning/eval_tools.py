"""Score tool-calling accuracy on a held-out chat JSONL set (e.g. data/xlam/eval.jsonl).

Metrics (per example):
  parse_ok      - output has at least one <tool_call> block and all of them are valid JSON
  names_match   - the multiset of called function names equals the reference
  exact_match   - the multiset of (name, arguments) calls equals the reference
  lenient_exact - exact_match, but also accepting calls in ```json blocks (content vs format)

    uv run python -m llm_finetuning.eval_tools                                   # base model
    uv run python -m llm_finetuning.eval_tools --adapter outputs/qwen-coder-xlam-lora
    uv run python -m llm_finetuning.eval_tools --rescore outputs/eval_base.jsonl
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm

from llm_finetuning.model import load_model
from llm_finetuning.train import load_jsonl

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
CODE_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def _to_calls(obj) -> list[dict]:
    objs = obj if isinstance(obj, list) else [obj]
    return [{"name": o.get("name"), "arguments": o.get("arguments", {})} for o in objs if isinstance(o, dict) and "name" in o]


def parse_calls(text: str, pattern: re.Pattern = TOOL_CALL_RE) -> tuple[list[dict], bool]:
    """Return (calls, ok): ok is False if no block was found or any block is invalid JSON."""
    blocks = pattern.findall(text)
    calls, ok = [], bool(blocks)
    for block in blocks:
        try:
            calls.extend(_to_calls(json.loads(block)))
        except json.JSONDecodeError:
            ok = False
    return calls, ok


def canon(call: dict) -> str:
    return json.dumps(call, sort_keys=True)


def score(text: str, ref: list[dict]) -> dict:
    pred, ok = parse_calls(text)
    lenient_pred, _ = parse_calls(text, TOOL_CALL_RE if pred else CODE_BLOCK_RE)
    return {
        "parse_ok": ok,
        "names_match": Counter(c["name"] for c in pred) == Counter(c["name"] for c in ref),
        "exact_match": Counter(map(canon, pred)) == Counter(map(canon, ref)),
        # Same as exact_match, but also accepts calls inside ```json blocks: isolates content from format
        "lenient_exact": Counter(map(canon, lenient_pred)) == Counter(map(canon, ref)),
    }


METRICS = ("parse_ok", "names_match", "exact_match", "lenient_exact")


def report(results: list[dict], label: str) -> None:
    n = len(results)
    print(f"\n{label} on {n} examples:")
    for metric in METRICS:
        print(f"  {metric:14s} {sum(r[metric] for r in results) / n:6.1%}")
    print("  exact_match by number of reference calls:")
    for k in sorted({len(r["reference"]) for r in results}):
        sub = [r for r in results if len(r["reference"]) == k]
        print(f"    {k} call(s): {sum(r['exact_match'] for r in sub) / len(sub):6.1%}  (lenient {sum(r['lenient_exact'] for r in sub) / len(sub):6.1%}, n={len(sub)})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", help="LoRA adapter path; omit to score the base model")
    parser.add_argument("--data", default="data/xlam/eval.jsonl")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--out", help="Write per-example predictions to this JSONL file")
    parser.add_argument("--rescore", help="Re-score a predictions JSONL written by --out, without running the model")
    args = parser.parse_args()

    if args.rescore:
        results = [{**r, **score(r["output"], r["reference"])} for r in load_jsonl(args.rescore)]
        report(results, args.rescore)
        return

    model, tokenizer = load_model(args.model_id, args.precision, adapter_path=args.adapter)
    tokenizer.padding_side = "left"
    rows = load_jsonl(args.data)[: args.limit]

    results = []
    for i in tqdm(range(0, len(rows), args.batch_size), desc="Evaluating"):
        batch = rows[i : i + args.batch_size]
        prompts = [
            tokenizer.apply_chat_template(r["messages"][:-1], tools=r.get("tools"), tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        for r, text in zip(batch, texts):
            ref = [tc["function"] for tc in r["messages"][-1]["tool_calls"]]
            results.append({"query": r["messages"][0]["content"], "output": text, "reference": ref, **score(text, ref)})

    report(results, args.adapter or f"{args.model_id} (base)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Predictions written to {args.out}")


if __name__ == "__main__":
    main()
