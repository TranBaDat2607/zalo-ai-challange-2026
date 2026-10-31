"""Model loading shared by training and inference."""
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

DEFAULT_LLM = "Qwen/Qwen3.5-4B"
DEFAULT_ASR = "vinai/PhoWhisper-medium"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_and_dtype():
    # Kaggle's T4 has no bf16, so fp16 is the GPU dtype here.
    return ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)


def load_llm(name: str, adapter: str = None):
    device, dtype = device_and_dtype()
    tokenizer = AutoTokenizer.from_pretrained(name)
    kwargs = dict(dtype=dtype, device_map={"": device})
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except ValueError:  # multimodal checkpoints only register under the image-text auto class
        model = AutoModelForImageTextToText.from_pretrained(name, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model


def render(tokenizer, messages: list, tools: list, add_generation_prompt: bool) -> str:
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False)
