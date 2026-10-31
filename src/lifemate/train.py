"""Fine-tune the LLM with LoRA on gold tool-call conversations.

    python -m lifemate.train --out outputs/train --holdout-file ids.json --epochs 2

Each sample is rendered with noisy ASR transcripts (when given) and with gold transcripts, so the model learns the
request behind the errors. Loss only falls on the assistant turns of the latest request.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from . import data, models, prompts

# Qwen3.5 mixes full attention (q/k/v/o_proj, every 4th layer) and linear attention (in_proj_*, out_proj); adapt both and the MLP.
_TARGETS = r"^(?!.*(visual|vision)).*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)$"


def encode(item: dict, transcripts: dict, catalog: dict, tokenizer, max_len: int):
    """(input_ids, labels) of one conversation, built segment by segment exactly as the agent loop sees it."""
    def tok(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    ids = tok(prompts.prompt_text(item, transcripts, catalog) + prompts.GEN_PREFIX)
    labels = [-100] * len(ids)
    for call, result in zip(item["label"]["tool_calls"], item["label"]["tool_results"]):
        target = tok(prompts.call_text(call["name"], call["arguments"]) + "<|im_end|>")
        ids += target
        labels += target
        context = tok("\n" + prompts.turn("user", prompts.result_text(result)) + prompts.GEN_PREFIX)
        ids += context
        labels += [-100] * len(context)
    target = tok(prompts.DONE + "<|im_end|>")
    ids += target
    labels += target
    if len(ids) > max_len:
        return None
    return torch.tensor([ids]), torch.tensor([labels])


def assistant_loss(model, ids, labels):
    """Logits only where there are labels: a full sequence costs gigabytes at this vocabulary size, too much for a T4."""
    targets = labels[0, 1:]
    positions = (targets != -100).nonzero()[:, 0]
    logits = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), targets[positions])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/train")
    ap.add_argument("--llm", default=models.DEFAULT_LLM)
    ap.add_argument("--holdout-file", default=None, help="JSON list of sample ids kept out of training")
    ap.add_argument("--transcripts", default=None, help="JSON file or folder {audio: text} with out-of-fold ASR text")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-seq-len", type=int, default=6500)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    models.seed_everything(args.seed)
    root = data.find_root("train")
    items = data.load_split("train", root)
    catalog = data.load_catalog("train", root)
    holdout = set(json.loads(Path(args.holdout_file).read_text())) if args.holdout_file else set()
    items = [i for i in items if i["id"] not in holdout]
    noisy = None
    if args.transcripts:
        from .infer import load_transcripts
        noisy = load_transcripts(args.transcripts)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, model = models.load_llm(args.llm)
    print("parameters", models.count_parameters(model), flush=True)
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_r, lora_dropout=0.05,
                                             target_modules=_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    device, dtype = models.device_and_dtype()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)

    encoded = []
    for item in items:
        variants = [prompts.gold_transcripts(item)]
        if noisy is not None:
            variants.append(noisy)
        for texts in variants:
            enc = encode(item, texts, catalog, tokenizer, args.max_seq_len)
            if enc is not None:
                encoded.append(enc)
    print(f"encoded {len(encoded)} conversations from {len(items)} samples, longest {max(e[0].shape[1] for e in encoded)}", flush=True)

    total_steps = args.max_steps or math.ceil(len(encoded) * args.epochs / args.grad_accum)
    warmup = max(10, total_steps // 20)
    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    deadline = time.monotonic() + args.max_hours * 3600
    rng = random.Random(args.seed)
    step, seen, running, epoch = 0, 0, 0.0, 0
    started = time.monotonic()
    model.train()
    done = False
    while not done:
        rng.shuffle(encoded)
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
            for group in optim.param_groups:
                group["lr"] = lr_at(step)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == 1:
                print(json.dumps({"epoch": round(seen / len(encoded), 3), "step": step, "of": total_steps,
                                  "loss": round(running / (args.grad_accum * (20 if step % 20 == 0 else 1)), 4),
                                  "lr": round(lr_at(step), 7), "elapsed_min": round((time.monotonic() - started) / 60, 1),
                                  "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}), flush=True)
                running = 0.0
            if step >= total_steps or time.monotonic() > deadline:
                done = True
                break
        epoch += 1

    model.save_pretrained(out / "adapter")
    metrics = {"steps": step, "seen": seen, "epochs": seen / len(encoded), "samples": len(items), "conversations": len(encoded),
               "minutes": (time.monotonic() - started) / 60,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics), flush=True)
    return metrics


if __name__ == "__main__":
    main()
