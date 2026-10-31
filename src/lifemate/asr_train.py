"""Fine-tune a Whisper checkpoint on the competition audio, with folds for honest out-of-fold transcripts.

    python -m lifemate.asr_train --out outputs/asr --model vinai/PhoWhisper-medium --folds 2 --epochs 6

GPU k trains on every fold except k and transcribes fold k, so the LLM can train on realistic ASR errors. With --full it
also trains one model on all samples and transcribes public test with it. Only train.jsonl and audio are read.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import data


def sample_folds(items: list, folds: int, seed: int) -> dict:
    """Whole samples stay together, so turns of one conversation never sit on both sides."""
    ids = sorted(i["id"] for i in items)
    random.Random(seed).shuffle(ids)
    return {sid: n % folds for n, sid in enumerate(ids)}


def clips_of(item: dict) -> list:
    out = [(t["audio"], t["audio_text"]) for t in item["history"] if t["role"] == "user" and t.get("audio")]
    return out + [(item["audio"], item["audio_text"])]


def train_one(args, train_clips: list, eval_clips: list, root: Path, tag: str):
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    from .asr import read_audio
    from .asr_eval import edit_distance, normal_tokens

    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model)
    # With LoRA only the adapter trains, so the frozen weights can stay in half precision and fit a T4.
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=torch.float16 if args.lora_r else torch.float32)
    model.generation_config.language = "vi"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    model.config.use_cache = False
    if args.lora_r:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
        model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.lora_r:
        model.enable_input_require_grads()
    model.to("cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    print(tag, "trainable", sum(p.numel() for p in params), flush=True)
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, foreach=False)
    scaler = torch.amp.GradScaler("cuda")

    tokenizer = processor.tokenizer
    tokenizer.set_prefix_tokens(language="vi", task="transcribe")
    start_token = (model.get_base_model() if args.lora_r else model).config.decoder_start_token_id

    def collate(batch):
        feats = processor([read_audio(str(root / a)) for a, _ in batch], sampling_rate=16000, return_tensors="pt")
        labels = tokenizer([t for _, t in batch], return_tensors="pt", padding=True, truncation=True, max_length=220)
        ids = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
        if (ids[:, 0] == start_token).all():  # the model puts the start token back when it shifts the labels
            ids = ids[:, 1:]
        return feats.input_features, ids

    @torch.inference_mode()
    def evaluate(clips, batch_size=16):
        model.eval()
        model.config.use_cache = True
        errors, words, texts = 0, 0, {}
        order = sorted(range(len(clips)), key=lambda i: len(clips[i][1]))
        for start in range(0, len(order), batch_size):
            part = [clips[i] for i in order[start:start + batch_size]]
            feats = processor([read_audio(str(root / a)) for a, _ in part], sampling_rate=16000, return_tensors="pt").input_features
            with torch.autocast("cuda", dtype=torch.float16):
                ids = model.generate(input_features=feats.to("cuda", dtype=torch.float16 if args.lora_r else torch.float32),
                                     do_sample=False, num_beams=1, max_new_tokens=220, language="vi", task="transcribe")
            for (audio, ref), text in zip(part, processor.batch_decode(ids, skip_special_tokens=True)):
                text = text.strip()
                texts[audio] = text
                r, h = normal_tokens(ref), normal_tokens(text)
                errors += edit_distance(r, h)
                words += len(r)
        model.train()
        model.config.use_cache = False
        return 100 * errors / max(words, 1), texts

    steps_per_epoch = len(train_clips) // args.batch_size
    total = int(steps_per_epoch * args.epochs)
    warmup = max(20, total // 20)
    rng = random.Random(args.seed)
    started, best, step = time.monotonic(), 1e9, 0
    history = []
    model.train()
    deadline = started + args.max_hours * 3600
    epoch = 0
    while step < total and time.monotonic() < deadline:
        epoch += 1
        order = list(train_clips)
        rng.shuffle(order)
        # Pools of similar length keep padding, and so memory, small.
        pools = [sorted(order[i:i + args.batch_size * 50], key=lambda c: len(c[1])) for i in range(0, len(order), args.batch_size * 50)]
        batches = [p[i:i + args.batch_size] for p in pools for i in range(0, len(p), args.batch_size)]
        rng.shuffle(batches)
        running = 0.0
        for n, batch in enumerate(batches):
            feats, ids = collate(batch)
            lr = args.lr * min(1.0, (step + 1) / warmup) * max(0.05, 1 - step / total)
            for g in optim.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_features=feats.to("cuda", dtype=torch.float16 if args.lora_r else torch.float32), labels=ids.to("cuda")).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            running += loss.item()
            step += 1
            if step % 50 == 0:
                print(json.dumps({"tag": tag, "step": step, "of": total, "loss": round(running / 50, 4), "lr": round(lr, 7),
                                  "min": round((time.monotonic() - started) / 60, 1),
                                  "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)
                running = 0.0
            if step >= total or time.monotonic() > deadline:
                break
        if eval_clips:
            wer, _ = evaluate(eval_clips[:400])
            history.append({"epoch": epoch, "wer": round(wer, 2)})
            print(json.dumps({"tag": tag, **history[-1], "min": round((time.monotonic() - started) / 60, 1)}), flush=True)
            if wer < best:
                best = wer
                model.save_pretrained(out / "best")
    if not eval_clips or best == 1e9:
        model.save_pretrained(out / "best")
    processor.save_pretrained(out / "best")
    (out / "history.json").write_text(json.dumps(history), encoding="utf-8")
    del model, optim
    torch.cuda.empty_cache()
    return out / "best"


def transcribe_with(best: Path, args, audio: list, root: Path) -> dict:
    from . import asr
    if args.lora_r:
        backend = asr.Whisper(args.model, adapter=str(best))
    else:
        backend = asr.Whisper(str(best))
    texts = backend.transcribe([str(root / a) for a in audio], args.batch_size_eval)
    return dict(zip(audio, texts))


def worker(args) -> None:
    root_dir = data.find_root("train")
    root = Path(root_dir) / "train"
    items = data.load_split("train", root_dir)
    folds = sample_folds(items, args.folds, args.seed)
    if args.fold >= 0:
        train_clips = [c for i in items if folds[i["id"]] != args.fold for c in clips_of(i)]
        eval_clips = [c for i in items if folds[i["id"]] == args.fold for c in clips_of(i)]
    else:
        train_clips = [c for i in items for c in clips_of(i)]
        eval_clips = []
    random.Random(args.seed).shuffle(eval_clips)
    tag = f"fold{args.fold}" if args.fold >= 0 else "full"
    print(tag, "train clips", len(train_clips), "eval clips", len(eval_clips), flush=True)
    best = train_one(args, train_clips, eval_clips, root, tag)
    if eval_clips:
        texts = transcribe_with(best, args, [a for a, _ in eval_clips], root)
        (Path(args.out) / f"oof_{args.fold}.json").write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding="utf-8")
    else:
        pub_dir = data.find_root("public_test")
        from .transcribe import paths_of
        audio = paths_of(data.load_split("public_test", pub_dir))
        texts = transcribe_with(best, args, audio, Path(pub_dir) / "public_test")
        (Path(args.out) / "public_test.json").write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/asr")
    ap.add_argument("--model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--fold", type=int, default=-2, help="internal: -1 trains on everything, k>=0 on all folds but k")
    ap.add_argument("--plan", default="0,1", help="comma list of folds per GPU run; 'full' for the all-data model")
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batch-size-eval", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gpus", type=int, default=2)
    args = ap.parse_args(argv)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.fold > -2:
        worker(args)
        return
    if args.gpus == 1:  # called from a jobs.py chain: stay on this process's GPU
        args.fold = -1 if args.plan == "full" else int(args.plan)
        worker(args)
        return
    procs = []
    for gpu, spec in enumerate(args.plan.split(",")):
        fold = -1 if spec == "full" else int(spec)
        cmd = [sys.executable, "-m", "lifemate.asr_train", "--out", args.out, "--model", args.model, "--folds", str(args.folds),
               "--fold", str(fold), "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
               "--batch-size-eval", str(args.batch_size_eval), "--lr", str(args.lr), "--lora-r", str(args.lora_r),
               "--max-hours", str(args.max_hours), "--seed", str(args.seed)]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
    codes = [p.wait() for p in procs]
    print("exit codes", codes, flush=True)
    merged = {}
    for f in sorted(Path(args.out).glob("oof_*.json")):
        merged.update(json.loads(f.read_text(encoding="utf-8")))
    if merged:
        (Path(args.out) / "train.json").write_text(json.dumps(merged, ensure_ascii=False, indent=0), encoding="utf-8")
    if any(codes):
        raise SystemExit(1)
    del np


if __name__ == "__main__":
    main()
