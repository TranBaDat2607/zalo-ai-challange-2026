"""The final offline solution: audio in, submission.jsonl out, ASR and LLM in one process on one GPU.

    python -m lifemate.solve --data /data --out result --llm models/llm --asr models/asr_medium

--data is the folder of a split (same layout as public_test) or a folder holding the split folder. Each sample gets exactly one
ToolEnv, and only zaic_tools touches its data. Models load from local paths, so nothing here needs a network.
"""
import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BUDGET_S = 27.0  # the limit is 30 s per sample; no new LLM step starts after this long


def locate_split(data_dir: Path) -> tuple:
    """(split name, root) such that root/split/split.jsonl exists, as ToolEnv expects."""
    for f in data_dir.glob("*.jsonl"):
        if f.stem != "sample_submission" and (data_dir / f"{f.stem}_environment").is_dir():
            # The split folder itself was mounted: give ToolEnv a parent folder that holds it.
            root = Path(tempfile.mkdtemp(prefix="lifemate_root_"))
            (root / f.stem).symlink_to(data_dir.resolve(), target_is_directory=True)
            return f.stem, root
    for d in data_dir.iterdir():
        if d.is_dir() and (d / f"{d.name}.jsonl").is_file():
            return d.name, data_dir
    raise SystemExit(f"no split found under {data_dir}")


def seed_all(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data")
    ap.add_argument("--out", default="result")
    ap.add_argument("--llm", required=True, help="local folder with the merged, text-only LLM")
    ap.add_argument("--asr", required=True, help="comma-separated local folders of ASR checkpoints")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    import torch

    from . import asr, data, models, prompts
    from .infer import Generator, merge_readings, run_agent

    seed_all(args.seed)
    split, root = locate_split(Path(args.data))
    items = data.load_split(split, root)
    catalog = data.load_catalog(split, root)
    tool_env = data.import_tool_env(split, root)
    if args.limit:
        items = items[: args.limit]

    readers = [asr.load(p) for p in args.asr.split(",")]
    tokenizer, model = models.load_llm(args.llm)
    model.eval()
    params = models.count_parameters(model)["total"] + sum(sum(p.numel() for p in r.model.parameters()) for r in readers)
    print(f"{split}: {len(items)} samples, {params / 1e9:.3f}B parameters in total", flush=True)
    if params >= 6e9:
        raise SystemExit("over the 6B parameter limit")
    gen = Generator(tokenizer, model, args.max_new_tokens)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total_s, slowest = 0.0, 0.0
    with open(out / "submission.jsonl", "w", encoding="utf-8") as fout:
        for n, item in enumerate(items):
            start = time.monotonic()
            env = tool_env(split, item["id"], root=root)  # exactly one per sample
            audio = [t["audio"] for t in item["history"] if t["role"] == "user" and t.get("audio")] + [item["audio"]]
            paths = [str(Path(root) / split / a) for a in audio]
            readings = [r.transcribe(paths, 8) for r in readers]
            texts = {a: merge_readings([reading[i] for reading in readings]) for i, a in enumerate(audio)}
            stats = run_agent(gen, env, prompts.prompt_text(item, texts, catalog), start + BUDGET_S, args.max_steps, denoise=args.denoise, catalog=catalog)
            fout.write(json.dumps({"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}, ensure_ascii=False) + "\n")
            fout.flush()
            seconds = time.monotonic() - start
            total_s, slowest = total_s + seconds, max(slowest, seconds)
            print(f"{n + 1}/{len(items)} {item['id']} {seconds:.1f}s steps={stats['steps']} {stats['stop']}", flush=True)
    print(f"mean {total_s / max(len(items), 1):.1f} s, slowest {slowest:.1f} s", flush=True)
    del torch


if __name__ == "__main__":
    main()
