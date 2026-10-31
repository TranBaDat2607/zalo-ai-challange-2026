"""Fine-tune the LLM with LoRA on gold tool-call conversations, holding some apps out to mimic unseen ones.

    python -m lifemate.train --out outputs/train --epochs 1
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from . import data, models, prompts

_ASSISTANT = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)
_USER = re.compile(r"<\|im_start\|>user\n(?!<tool_response>)")
# Text-model attention only; the vision tower of multimodal checkpoints stays frozen.
_TARGETS = r"^(?!.*(visual|vision)).*\.(q|k|v|o)_proj$"


def split_apps(items: list, n_holdout: int, seed: int) -> tuple:
    """Hold out whole apps. A sample is held out if any of its gold calls uses one."""
    apps = sorted({c["name"].split(".")[0] for i in items for c in i["label"]["tool_calls"]} - {"sys"})
    held = set(random.Random(seed).sample(apps, min(n_holdout, len(apps))))
    train, holdout = [], []
    for item in items:
        used = {c["name"].split(".")[0] for c in item["label"]["tool_calls"]}
        (holdout if used & held else train).append(item)
    return train, holdout, sorted(held)


def encode(item: dict, catalog: dict, tokenizer, max_len: int):
    """input_ids and labels, with loss only on assistant turns: tool results and prompts are never targets."""
    text = models.render(tokenizer, prompts.gold_conversation(item), prompts.tool_schemas(item, catalog), False)
    spans = [m.span(1) for m in _ASSISTANT.finditer(text)]
    if not spans:
        raise ValueError("no assistant turns found; this trainer expects a ChatML template")
    # History turns precede the gold turns, so keep only spans after the request itself. The template renders
    # tool results as user turns too, and those must not count as the request.
    last_user = max(m.start() for m in _USER.finditer(text))
    spans = [s for s in spans if s[0] > last_user]
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    labels = [t if any(a <= s < b for a, b in spans) else -100 for t, (s, _) in zip(ids, enc["offset_mapping"])]
    return torch.tensor([ids]), torch.tensor([labels])


def assistant_loss(model, ids, labels):
    """Logits only where there are labels: a full sequence costs about 5 GB at this vocabulary size, too much for a T4."""
    targets = labels[0, 1:]
    positions = (targets != -100).nonzero()[:, 0]
    logits = model(input_ids=ids, logits_to_keep=positions).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), targets[positions])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/train")
    ap.add_argument("--llm", default=models.DEFAULT_LLM)
    ap.add_argument("--holdout-apps", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps; 0 means all")
    ap.add_argument("--max-seq-len", type=int, default=7000, help="longer samples are dropped; attention memory is quadratic and a T4 has 15 GB")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-hours", type=float, default=11.0, help="save and stop before the 12 h kernel limit")
    ap.add_argument("--longest-first", action="store_true", help="for smoke runs: hit the memory peak immediately")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    models.seed_everything(args.seed)
    root = data.find_root("train")
    items = data.load_split("train", root)
    catalog = data.load_catalog("train", root)
    train, holdout, held = split_apps(items, args.holdout_apps, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout_ids.json").write_text(json.dumps([i["id"] for i in holdout]))
    print(f"train {len(train)} holdout {len(holdout)} held-out apps {held}", flush=True)

    tokenizer, model = models.load_llm(args.llm)
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                             target_modules=_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    device, dtype = models.device_and_dtype()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
    encoded = [e for e in (encode(i, catalog, tokenizer, args.max_seq_len) for i in train) if e is not None]
    print(f"encoded {len(encoded)} of {len(train)} samples within {args.max_seq_len} tokens", flush=True)

    deadline = time.monotonic() + args.max_hours * 3600
    rng, step, seen, running, stop = random.Random(args.seed), 0, 0, 0.0, False
    model.train()
    for epoch in range(args.epochs):
        rng.shuffle(encoded)
        if args.longest_first:
            encoded.sort(key=lambda e: -e[0].shape[1])
        for ids, labels in encoded:
            with torch.autocast(device, dtype=dtype, enabled=dtype == torch.float16):
                loss = assistant_loss(model, ids.to(device), labels.to(device))
            scaler.scale(loss / args.grad_accum).backward()
            running += loss.item()
            seen += 1
            if seen % args.grad_accum:
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                print(json.dumps({"epoch": epoch, "step": step, "loss": round(running / seen, 4)}), flush=True)
            stop = (args.max_steps and step >= args.max_steps) or time.monotonic() > deadline
            if stop:
                break
        if stop:
            break

    model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    metrics = {"steps": step, "samples_seen": seen, "mean_loss": running / max(seen, 1), "held_out_apps": held,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics), flush=True)
    return metrics


if __name__ == "__main__":
    main()
