"""Fine-tune a Whisper checkpoint on the competition audio, with folds for honest out-of-fold transcripts.

    python -m lifemate.asr_train --out outputs/asr --model vinai/PhoWhisper-large --folds 4 --plan 0 --lora-r 32

A run with --plan k trains on every fold except k and transcribes fold k, so the LLM can train on realistic ASR errors.
--plan full trains on all samples and transcribes public test. Only train.jsonl and the audio are read.
"""
import argparse
import json
import random
import time
from pathlib import Path

from . import data, schedule


def sample_folds(items: list, folds: int, seed: int) -> dict:
    """Whole samples stay together, so turns of one conversation never sit on both sides."""
    ids = sorted(i["id"] for i in items)
    random.Random(seed).shuffle(ids)
    return {sid: n % folds for n, sid in enumerate(ids)}


def clips_of(item: dict) -> list:
    out = [(t["audio"], t["audio_text"]) for t in item["history"] if t["role"] == "user" and t.get("audio")]
    return out + [(item["audio"], item["audio_text"])]


class Collate:
    """Runs in DataLoader workers: audio files and log-mel features are the CPU part of a step."""

    def __init__(self, processor, root: Path):
        self.processor, self.root = processor, root
        self.processor.tokenizer.set_prefix_tokens(language="vi", task="transcribe")

    def __call__(self, batch: list):
        from .asr import log_mel, read_audio
        feats = log_mel(self.processor.feature_extractor, [read_audio(str(self.root / a)) for a, _ in batch])
        labels = self.processor.tokenizer([t for _, t in batch], return_tensors="pt", padding=True, truncation=True, max_length=220)
        return feats, labels.input_ids.masked_fill(labels.attention_mask == 0, -100)


def make_batches(clips: list, batch_size: int, rng: random.Random) -> list:
    """Pools of similar length keep padding, and so time and memory, small."""
    order = list(clips)
    rng.shuffle(order)
    size = batch_size * 40
    pools = [sorted(order[i:i + size], key=lambda c: len(c[1])) for i in range(0, len(order), size)]
    batches = [p[i:i + batch_size] for p in pools for i in range(0, len(p), batch_size)]
    rng.shuffle(batches)
    return batches


def train_one(args, train_clips: list, eval_clips: list, root: Path, tag: str):
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    from .asr import enable_short_context, greedy_decode, log_mel, read_audio, restore_full_context, token_limits
    from .asr_eval import edit_distance, normal_tokens

    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model)
    dtype = torch.float16 if args.lora_r else torch.float32  # only the adapter trains, so the rest can stay in half precision
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    model.config.apply_spec_augment = args.spec_augment > 0
    model.config.mask_time_prob = args.spec_augment
    model.config.mask_feature_prob = args.spec_augment
    model.config.use_cache = False
    enable_short_context(model)
    base = model
    if args.lora_r:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
        model.print_trainable_parameters()
    elif args.freeze_encoder:
        for p in base.get_encoder().parameters():
            p.requires_grad_(False)
    if not args.no_checkpointing:  # without it, a batch of long clips takes more than a T4 has
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.lora_r:
            model.enable_input_require_grads()
    model.to("cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    print(tag, "trainable", sum(p.numel() for p in params), flush=True)
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, foreach=False)
    scaler = torch.amp.GradScaler("cuda")
    collate = Collate(processor, root)
    tokenizer = processor.tokenizer
    prompt, eos, start = tokenizer.prefix_tokens, tokenizer.eos_token_id, base.config.decoder_start_token_id

    def evaluate(clips, batch_size=16):
        model.eval()
        base.config.use_cache = True
        errors, words = 0, 0
        order = sorted(range(len(clips)), key=lambda i: len(clips[i][1]))
        for begin in range(0, len(order), batch_size):
            part = [clips[i] for i in order[begin:begin + batch_size]]
            audio = [read_audio(str(root / a)) for a, _ in part]
            feats = log_mel(processor.feature_extractor, audio).to("cuda", dtype=dtype)
            with torch.autocast("cuda", dtype=torch.float16):
                ids = greedy_decode(base, feats, prompt, eos, token_limits(audio))
            for (_, ref), text in zip(part, processor.batch_decode(ids, skip_special_tokens=True)):
                r, h = normal_tokens(ref), normal_tokens(text.strip())
                errors += edit_distance(r, h)
                words += len(r)
        model.train()
        base.config.use_cache = False
        return 100 * errors / max(words, 1)

    def backward(feats, ids) -> float:
        """A function, so that the graph of a step that runs out of memory dies with its frame."""
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_features=feats.to("cuda", dtype=dtype), labels=ids.to("cuda")).loss
        scaler.scale(loss).backward()
        return loss.item()

    def save(path):
        restore_full_context(base)  # the forward pre-hook shortens the table again on the next batch
        model.save_pretrained(path)
        processor.save_pretrained(path)

    steps_per_epoch = len(train_clips) // args.batch_size
    total = int(steps_per_epoch * args.epochs)
    warmup = max(20, total // 20)
    rng = random.Random(args.seed)
    started, best, step, epoch = time.monotonic(), 1e9, 0, 0
    history = []

    def report_wer():
        history.append({"epoch": epoch, "wer": round(evaluate(eval_clips[:args.eval_clips]), 2)})
        print(json.dumps({"tag": tag, **history[-1], "min": round((time.monotonic() - started) / 60, 1)}), flush=True)
        return history[-1]["wer"]

    if eval_clips:
        report_wer()
    trained_from = time.monotonic()
    deadline = trained_from + args.max_hours * 3600
    model.train()
    while step < total and time.monotonic() < deadline:
        epoch += 1
        running, count = 0.0, 0
        loader = torch.utils.data.DataLoader(make_batches(train_clips, args.batch_size, rng), batch_size=None, num_workers=2,
                                             collate_fn=collate, prefetch_factor=4)
        for feats, ids in loader:
            if (ids[:, 0] == start).all():  # the model puts the start token back when it shifts the labels
                ids = ids[:, 1:]
            used = 0.0 if args.no_time_decay else (time.monotonic() - trained_from) / max(1.0, deadline - trained_from)
            lr = schedule.linear(step, warmup, total, args.lr, used)  # the decay ends at the deadline if that comes first
            for g in optim.param_groups:
                g["lr"] = lr
            try:
                value = backward(feats, ids)
            except torch.cuda.OutOfMemoryError:  # one very long batch must not cost the whole run
                value = None
            if value is None:  # outside the except block: the failed step's graph is gone by now
                print(json.dumps({"tag": tag, "skipped_batch_frames": feats.shape[-1]}), flush=True)
                optim.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                step += 1
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            running += value
            count += 1
            step += 1
            if step % 100 == 0:
                print(json.dumps({"tag": tag, "step": step, "of": total, "loss": round(running / count, 4), "lr": round(lr, 7),
                                  "min": round((time.monotonic() - started) / 60, 1),
                                  "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)
                running, count = 0.0, 0
            if step >= total or time.monotonic() > deadline:
                break
        if eval_clips:
            wer = report_wer()
            if wer < best:
                best = wer
                save(out / "best")
    if not eval_clips:
        save(out / "best")
    (out / "history.json").write_text(json.dumps(history), encoding="utf-8")
    del model, optim
    torch.cuda.empty_cache()
    return out / "best"


def transcribe_with(best: Path, args, audio: list, root: Path) -> dict:
    from . import asr
    backend = asr.Whisper(args.model, adapter=str(best)) if args.lora_r else asr.Whisper(str(best))
    return dict(zip(audio, backend.transcribe([str(root / a) for a in audio], args.batch_size_eval)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/asr")
    ap.add_argument("--model", default="vinai/PhoWhisper-large")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--plan", default="0", help="fold to hold out, or 'full' for the all-data model")
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batch-size-eval", type=int, default=16)
    ap.add_argument("--eval-clips", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--freeze-encoder", action="store_true", help="without LoRA: train the decoder only, which fits a T4")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--spec-augment", type=float, default=0.05)
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--no-time-decay", action="store_true", help="decay by steps only, even when --max-hours ends the run first")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    fold = -1 if args.plan == "full" else int(args.plan)
    root_dir = data.find_root("train")
    root = Path(root_dir) / "train"
    items = data.load_split("train", root_dir)
    folds = sample_folds(items, args.folds, args.seed)
    if fold >= 0:
        train_clips = [c for i in items if folds[i["id"]] != fold for c in clips_of(i)]
        eval_clips = [c for i in items if folds[i["id"]] == fold for c in clips_of(i)]
    else:
        train_clips, eval_clips = [c for i in items for c in clips_of(i)], []
    random.Random(args.seed).shuffle(eval_clips)
    tag = f"fold{fold}" if fold >= 0 else "full"
    print(tag, "train clips", len(train_clips), "eval clips", len(eval_clips), flush=True)
    best = train_one(args, train_clips, eval_clips, root, tag)
    if eval_clips:
        texts = transcribe_with(best, args, [a for a, _ in eval_clips], root)
        (Path(args.out) / f"oof_{fold}.json").write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding="utf-8")
    else:
        from .transcribe import paths_of
        pub_dir = data.find_root("public_test")
        audio = paths_of(data.load_split("public_test", pub_dir))
        texts = transcribe_with(best, args, audio, Path(pub_dir) / "public_test")
        (Path(args.out) / "public_test.json").write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()
