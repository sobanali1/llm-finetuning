"""Convert Salesforce/xlam-function-calling-60k into chat-format JSONL with tools.

Output lines: {"tools": [<OpenAI-style tool>], "messages": [user, assistant(tool_calls)]}
Examples longer than --max-len tokens are dropped (never truncated).

    uv run python scripts/prepare_xlam.py --n-train 5000 --n-eval 300
"""

import argparse
import json
import re
import statistics
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

SIMPLE_TYPES = {
    "str": "string", "string": "string",
    "int": "integer", "integer": "integer",
    "float": "number", "number": "number",
    "bool": "boolean", "boolean": "boolean",
    "dict": "object", "object": "object",
}
ARRAY_TYPES = {"list", "tuple", "set", "array"}


def to_schema(ptype: str) -> dict:
    """Map an xLAM type string like 'List[int], optional' to a JSON Schema fragment."""
    t = re.sub(r",\s*optional", "", ptype, flags=re.I).strip()
    m = re.fullmatch(r"(\w+)\[(.*)\]", t)
    base, inner = (m.group(1), m.group(2)) if m else (t, "")
    base = base.lower()
    if base in ARRAY_TYPES:
        items = to_schema(inner) if inner and base == "list" else {}
        return {"type": "array", **({"items": items} if items else {})}
    if base in SIMPLE_TYPES:
        return {"type": SIMPLE_TYPES[base]}
    return {}  # Union / Any / Callable etc: leave untyped


def convert_tool(tool: dict) -> dict:
    params = tool.get("parameters") or {}
    if "properties" in params:  # already JSON Schema
        schema = params
    else:
        props, required = {}, []
        for name, spec in params.items():
            ptype = spec.get("type", "str")
            prop = to_schema(ptype)
            prop["description"] = spec.get("description", "")
            if spec.get("default") not in (None, ""):
                prop["default"] = spec["default"]
            props[name] = prop
            if "optional" not in ptype.lower():
                required.append(name)
        schema = {"type": "object", "properties": props, "required": required}
    return {"type": "function", "function": {"name": tool["name"], "description": tool.get("description", ""), "parameters": schema}}


def convert_row(row: dict) -> dict:
    tools = [convert_tool(t) for t in json.loads(row["tools"])]
    calls = [{"type": "function", "function": {"name": a["name"], "arguments": a["arguments"]}} for a in json.loads(row["answers"])]
    return {
        "tools": tools,
        "messages": [
            {"role": "user", "content": row["query"]},
            {"role": "assistant", "content": "", "tool_calls": calls},
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-eval", type=int, default=300)
    parser.add_argument("--max-len", type=int, default=1536)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--out", default="data/xlam")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train").shuffle(seed=args.seed)

    needed = args.n_train + args.n_eval
    kept, lengths, dropped = [], [], 0
    for row in ds:
        rec = convert_row(row)
        text = tokenizer.apply_chat_template(rec["messages"], tools=rec["tools"], tokenize=False)
        n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n > args.max_len:
            dropped += 1
            continue
        kept.append(rec)
        lengths.append(n)
        if len(kept) == needed:
            break

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = {"eval": kept[: args.n_eval], "train": kept[args.n_eval :]}
    for name, rows in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} examples to {out / f'{name}.jsonl'}")

    lengths.sort()
    print(f"Dropped {dropped} examples over {args.max_len} tokens")
    print(f"Token lengths: mean {statistics.mean(lengths):.0f}, median {lengths[len(lengths) // 2]}, "
          f"p95 {lengths[int(len(lengths) * 0.95)]}, max {lengths[-1]}")


if __name__ == "__main__":
    main()
