"""Model/tokenizer loading shared by inference and (later) fine-tuning."""

from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(model_id: str, precision: str = "fp16", device_map: str = "auto", adapter_path: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Hub kernels (liger etc.) need triton, which has no official Windows build
    kwargs: dict = {"device_map": device_map, "use_kernels": False}
    if precision == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    elif precision == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "bf16":
        kwargs["dtype"] = torch.bfloat16
    else:
        kwargs["dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer
