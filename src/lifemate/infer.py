"""Run the agent on a split and write submission.jsonl plus metrics.json, one process per GPU.

    python -m lifemate.infer --split public_test --out outputs/run --transcripts-dir path
    python -m lifemate.infer --split train --transcripts gold --ids-file holdout.json --out outputs/run

Each sample gets exactly one ToolEnv and only zaic_tools touches its data; <split>_environment/ is never read here.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import data, prompts

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_DATETIME = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})(:\d{2})?(Z|[+-]\d{2}:?\d{2})?$")
MAX_CONTEXT = 16384  # competition limit on the LLM context length


def parse_call(text: str):
    """(name, arguments) of the first tool call in a generated turn, None if the turn holds no well-formed call."""
    match = _CALL.search(text)
    raw = match.group(1) if match else None
    if raw is None:
        open_at = text.find("<tool_call>")  # the turn may have hit the token limit before the closing tag
        if open_at < 0:
            return None
        raw = text[open_at + len("<tool_call>"):].strip()
    try:
        call = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments", {}), dict):
        return call["name"], call.get("arguments") or {}
    return None


def tidy(name: str, arguments: dict, catalog: dict = None) -> dict:
    """Put arguments in the exact form gold always uses, since the scorer and the state hash compare them as they are.

    ask_missing_info params are sorted, date-times carry seconds and offset, numbers have their schema type, and an
    empty optional value is left out.
    """
    if name == "sys.ask_missing_info" and isinstance(arguments.get("params"), list):
        arguments = {**arguments, "params": sorted(str(p) for p in arguments["params"])}
    props = ((catalog or {}).get(name, {}).get("parameters") or {}).get("properties") or {}
    out = {}
    for key, value in arguments.items():
        if value in (None, "", [], {}):
            continue
        spec = props.get(key, {})
        if spec.get("type") == "integer" and isinstance(value, str) and re.fullmatch(r"-?\d+", value):
            value = int(value)
        elif spec.get("type") == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        if isinstance(value, str) and (spec.get("format") == "date-time" or "ISO-8601" in (spec.get("description") or "")):
            match = _DATETIME.match(value)
            if match:
                value = f"{match.group(1)}{match.group(2) or ':00'}{match.group(3) or '+07:00'}"
        out[key] = value
    return out


def unseen_reference(name: str, arguments: dict, catalog: dict, context: str):
    """An ID argument nothing has shown so far (gold: 1 case in 1,278). Such a call would do nothing but cost precision."""
    props = ((catalog or {}).get(name, {}).get("parameters") or {}).get("properties") or {}
    for key, value in arguments.items():
        if props.get(key, {}).get("x-ref") and isinstance(value, str) and value not in context:
            return key, value
    return None


class Generator:
    """Greedy decoding that keeps the KV cache between steps: each step only feeds what is new."""

    def __init__(self, tokenizer, model, max_new_tokens: int):
        import torch
        self.torch, self.tokenizer, self.model = torch, tokenizer, model
        self.max_new_tokens = max_new_tokens
        self.stop_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def encode(self, text: str) -> list:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def generate(self, ids: list, cache, fed: int):
        """Returns (generated ids, cache, tokens the cache has seen). ``ids`` is the whole conversation so far."""
        torch = self.torch
        device = self.model.device
        generated, step = [], ids[fed:]
        with torch.inference_mode():
            for _ in range(self.max_new_tokens):
                out = self.model(input_ids=torch.tensor([step], device=device), past_key_values=cache,
                                 use_cache=True, logits_to_keep=1)
                cache, fed = out.past_key_values, fed + len(step)
                token = int(out.logits[0, -1].argmax())
                generated.append(token)
                if token == self.stop_id:
                    break
                step = [token]
        return generated, cache, fed


def run_agent(gen: Generator, env, prompt: str, deadline: float, max_steps: int, repairs: int = 2, denoise: bool = False,
              catalog: dict = None) -> dict:
    """Calls ``env`` until the model stops. env.validate is free, so a rejected call never reaches the call log."""
    stats = {"steps": 0, "repairs": 0, "max_prompt_tokens": 0, "stop": "done", "gen_tokens": 0, "turns": []}
    ids = gen.encode(prompt + (prompts.THINK_OPEN if denoise else prompts.GEN_PREFIX))
    cache, fed = None, 0
    seen_calls = set()
    context = prompt
    while stats["steps"] < max_steps:
        if time.monotonic() > deadline:
            stats["stop"] = "budget"
            break
        if len(ids) + gen.max_new_tokens > MAX_CONTEXT:
            stats["stop"] = "context"
            break
        stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], len(ids))
        new, cache, fed = gen.generate(ids, cache, fed)
        stats["gen_tokens"] += len(new)
        text = gen.tokenizer.decode(new, skip_special_tokens=False)
        stats["turns"].append(text.replace("<|im_end|>", ""))
        ids = ids + new
        if new[-1] != gen.stop_id:  # cut off by the token limit: close the turn before feeding anything else
            ids += gen.encode("<|im_end|>")
        parsed = parse_call(text)
        if parsed is None:
            break
        name, arguments = parsed
        arguments = tidy(name, arguments, catalog)
        check = env.validate(name, arguments)
        unseen = unseen_reference(name, arguments, catalog, context) if check["ok"] else None
        if not check["ok"] or unseen:
            stats["repairs"] += 1
            if stats["repairs"] > repairs:
                stats["stop"] = "invalid"
                break
            error = check["error"] if not check["ok"] else f"{unseen[0]}={unseen[1]} chưa có trong kết quả nào, hãy gọi tool đọc trước"
            result = {"ok": False, "error": error}
        else:
            key = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
            if key in seen_calls:  # the same call twice is a loop, and it would only cost precision
                stats["stop"] = "repeat"
                break
            seen_calls.add(key)
            result = env.call(name, arguments)
            stats["steps"] += 1
            if name == "sys.ask_missing_info":  # always the last call in gold: the agent waits for the user
                stats["stop"] = "asked"
                break
        text = prompts.result_text(result)
        context += text
        ids += gen.encode("\n" + prompts.turn("user", text) + prompts.GEN_PREFIX)
    else:
        stats["stop"] = "max_steps"
    return stats


def load_transcripts(path: str) -> dict:
    """{audio path: text} from a JSON file or from every *.json under a folder.

    A comma-separated list merges several ASR systems: the model sees each differing reading, split by " | ".
    """
    if "," in path:
        parts = [load_transcripts(p) for p in path.split(",")]
        return {audio: merge_readings([part.get(audio, "") for part in parts]) for audio in parts[0]}
    if path.startswith("auto:"):  # a file from an attached kernel, wherever Kaggle mounted it
        name = path[len("auto:"):]
        for d, _, files in os.walk("/kaggle/input"):
            if name in files:
                return load_transcripts(os.path.join(d, name))
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    p = Path(path)
    files = sorted(p.rglob("*.json")) if p.is_dir() else [p]
    out = {}
    for f in files:
        out.update(json.loads(f.read_text(encoding="utf-8")))
    return out


def merge_readings(texts: list) -> str:
    seen, out = set(), []
    for text in texts:
        key = " ".join(re.findall(r"[^\W_]+", text.lower()))
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return " | ".join(out)


def worker(args) -> None:
    from . import models, scorer
    import torch

    models.seed_everything(args.seed)
    root = data.find_root(args.split)
    items = data.load_split(args.split, root)
    catalog = data.load_catalog(args.split, root)
    tool_env = data.import_tool_env(args.split, root)
    if args.ids_file:
        keep = data.id_set(args.ids_file)
        items = [i for i in items if i["id"] in keep]
    if args.limit:
        items = items[: args.limit]
    items = items[args.shard::args.shards]

    tokenizer, model = models.load_llm(args.llm, args.adapter)
    model.eval()
    print("llm parameters", models.count_parameters(model), flush=True)
    gen = Generator(tokenizer, model, args.max_new_tokens)
    transcripts = None if args.transcripts == "gold" else load_transcripts(args.transcripts)
    out = Path(args.out)
    with open(out / f"submission.{args.shard}.jsonl", "w", encoding="utf-8") as fout, \
            open(out / f"detail.{args.shard}.jsonl", "w", encoding="utf-8") as fdet:
        for n, item in enumerate(items):
            start = time.monotonic()
            env = tool_env(args.split, item["id"], root=root)  # exactly one per sample
            texts = prompts.gold_transcripts(item) if transcripts is None else transcripts
            stats = run_agent(gen, env, prompts.prompt_text(item, texts, catalog), start + args.budget_s, args.max_steps,
                              denoise=args.denoise, catalog=catalog)
            calls, state_hash = env.get_tool_calls(), env.get_state_hash()
            fout.write(json.dumps({"id": item["id"], "tool_calls": calls, "state_hash": state_hash}, ensure_ascii=False) + "\n")
            fout.flush()
            row = {"id": item["id"], "seconds": round(time.monotonic() - start, 2), **stats, "request": texts[item["audio"]]}
            if "label" in item:
                row["gold"] = item["label"]["tool_calls"]
                row["pred"] = calls
                gold_hash = scorer.gold_hash(tool_env, args.split, item, root)
                row["hash_ok"] = gold_hash == state_hash
                row["score"] = scorer.score_sample(calls, state_hash, item["label"]["tool_calls"], gold_hash, catalog)
            fdet.write(json.dumps(row, ensure_ascii=False) + "\n")
            fdet.flush()
            print(f"{n + 1}/{len(items)} {item['id']} {row['seconds']}s steps={stats['steps']} {stats['stop']} "
                  f"score={row.get('score')}", flush=True)
    del torch


def merge(args) -> dict:
    out = Path(args.out)
    rows, lines = [], {}
    for f in sorted(out.glob("detail.*.jsonl")):
        rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    for f in sorted(out.glob("submission.*.jsonl")):
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                lines[json.loads(x)["id"]] = x
    root = data.find_root(args.split)
    order = [i["id"] for i in data.load_split(args.split, root)]
    kept = [lines[i] for i in order if i in lines]
    (out / "submission.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    seconds = sorted(r["seconds"] for r in rows)
    metrics = {"split": args.split, "samples": len(rows), "llm": args.llm, "adapter": args.adapter,
               "transcripts": args.transcripts, "seconds_mean": sum(seconds) / max(len(seconds), 1),
               "seconds_max": seconds[-1] if seconds else None, "over_30s": sum(s > 30 for s in seconds),
               "stops": {s: sum(r["stop"] == s for r in rows) for s in {r["stop"] for r in rows}}}
    if rows and "score" in rows[0]:
        metrics["score"] = 100 * sum(r["score"] for r in rows) / len(rows)
        metrics["hash_ok_pct"] = 100 * sum(r["hash_ok"] for r in rows) / len(rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics


def main(argv=None) -> None:
    from .models import DEFAULT_LLM
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--out", default="outputs/infer")
    ap.add_argument("--llm", default=DEFAULT_LLM)
    ap.add_argument("--adapter", default=None, help="adapter folder, or 'auto' to find it under /kaggle/input")
    ap.add_argument("--transcripts", default="gold", help="'gold' (train only), a JSON file {audio: text} or a folder of them")
    ap.add_argument("--ids-file", default=None, help="JSON list of sample ids to keep")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--budget-s", type=float, default=25.0, help="no new step after this long; the limit is 30 s")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--shards", type=int, default=1)
    args, _ = ap.parse_known_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.adapter and args.adapter.startswith("auto"):  # "auto:fold_dn" picks the adapter whose path contains that run name
        wanted = args.adapter[5:]
        found = [str(d) for d in data.walk_input("adapter_config.json") if not wanted or f"/{wanted}/" in str(d) + "/"]
        print("adapters found:", found, flush=True)
        if not found:
            raise SystemExit(f"no adapter matches {args.adapter}")
        args.adapter = found[0]
    if args.shard >= 0:
        worker(args)
        if args.shards == 1:
            merge(args)
        return
    argv_rest = sys.argv[1:] if argv is None else argv
    argv_rest = [a for a in argv_rest]
    if args.adapter:
        argv_rest = _replace_arg(argv_rest, "--adapter", args.adapter)
    procs = []
    for gpu in range(args.gpus):
        cmd = [sys.executable, "-m", "lifemate.infer", *argv_rest, "--shard", str(gpu), "--shards", str(args.gpus)]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
    codes = [p.wait() for p in procs]
    print("worker exit codes", codes, flush=True)
    merge(args)
    if any(codes):
        raise SystemExit(1)


def _replace_arg(argv: list, flag: str, value: str) -> list:
    out = list(argv)
    if flag in out:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


if __name__ == "__main__":
    main()
