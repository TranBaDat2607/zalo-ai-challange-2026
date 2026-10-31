"""Run the agent on a split and write submission.jsonl plus metrics.json.

    python -m lifemate.infer --split public_test --out outputs/run
    python -m lifemate.infer --split train --asr gold --limit 50 --out outputs/run
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch

from . import data, models, prompts, scorer

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNCTION = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.S)
MAX_CONTEXT = 16384  # competition limit on the LLM context length


def _xml_value(raw: str, schema: dict):
    """Strings stay verbatim so that an ID like "0123" keeps its form; other types are JSON in the template."""
    if schema.get("type") == "string":
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_calls(text: str, catalog: dict) -> list:
    """Tool calls in a generated turn, in Qwen3.5's XML form or Qwen3's JSON form. Malformed ones are dropped."""
    calls = []
    for raw in _CALL.findall(text):
        xml = _FUNCTION.search(raw)
        if xml:
            name = xml.group(1).strip()
            props = catalog.get(name, {}).get("parameters", {}).get("properties", {})
            arguments = {k: _xml_value(v.strip("\n"), props.get(k, {})) for k, v in _PARAM.findall(xml.group(2))}
            calls.append({"name": name, "arguments": arguments})
            continue
        try:
            call = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments", {}), dict):
            calls.append({"name": call["name"], "arguments": call.get("arguments", {})})
    return calls


class Agent:
    def __init__(self, tokenizer, model, catalog: dict, max_new_tokens: int, max_steps: int, budget_s: float):
        self.tokenizer, self.model, self.catalog = tokenizer, model, catalog
        self.max_new_tokens, self.max_steps, self.budget_s = max_new_tokens, max_steps, budget_s

    def generate(self, messages: list, tools: list):
        text = models.render(self.tokenizer, messages, tools, add_generation_prompt=True)
        ids = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        size = ids["input_ids"].shape[1]
        if size + self.max_new_tokens > MAX_CONTEXT:
            return None, size
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True)
        return self.tokenizer.decode(out[0][size:], skip_special_tokens=False), size

    def run(self, env, messages: list, tools: list, deadline: float) -> dict:
        """Calls ``env`` until the model stops. env.validate is free, so rejected writes never reach the call log."""
        stats = {"steps": 0, "max_prompt_tokens": 0, "stop": "done"}
        while stats["steps"] < self.max_steps:
            if time.monotonic() > deadline:
                stats["stop"] = "budget"
                break
            text, size = self.generate(messages, tools)
            stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], size)
            if text is None:
                stats["stop"] = "context"
                break
            stats["steps"] += 1
            calls = parse_calls(text, self.catalog)
            if not calls:
                break
            for call in calls:
                check = env.validate(call["name"], call["arguments"])
                result = env.call(call["name"], call["arguments"]) if check["ok"] else {"ok": False, "error": check["error"]}
                messages += [prompts.call_message(call["name"], call["arguments"]), prompts.result_message(result)]
        else:
            stats["stop"] = "max_steps"
        return stats


class Whisper:
    def __init__(self, name: str):
        from transformers import pipeline
        device, dtype = models.device_and_dtype()
        self.pipe = pipeline("automatic-speech-recognition", model=name, device=device, dtype=dtype)

    def transcribe(self, item: dict, split_dir: Path) -> dict:
        paths = [t["audio"] for t in item["history"] if t["role"] == "user"] + [item["audio"]]
        out = self.pipe([str(split_dir / p) for p in paths], chunk_length_s=30,
                        generate_kwargs={"language": "vi", "task": "transcribe", "do_sample": False})
        return {p: o["text"].strip() for p, o in zip(paths, out)}


def auto_adapter() -> str:
    """Adapter from an attached training kernel, if any."""
    for d in data.walk_input("adapter_config.json"):
        return str(d)
    return None


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--out", default="outputs/infer")
    ap.add_argument("--llm", default=models.DEFAULT_LLM)
    ap.add_argument("--asr", default=models.DEFAULT_ASR, help="HF model id, or 'gold' to use train transcripts")
    ap.add_argument("--adapter", default=None, help="adapter folder, or 'auto' to find it under /kaggle/input")
    ap.add_argument("--ids-file", default=None, help="JSON list of sample ids to keep, e.g. a training run's holdout_ids.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--budget-s", type=float, default=25.0, help="no new LLM step after this long; the limit is 30 s")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    models.seed_everything(args.seed)
    root = data.find_root(args.split)
    items = data.load_split(args.split, root)
    catalog = data.load_catalog(args.split, root)
    tool_env = data.import_tool_env(args.split, root)
    if args.ids_file:
        keep = set(json.loads(Path(args.ids_file).read_text()))
        items = [i for i in items if i["id"] in keep]
    if args.limit:
        items = items[: args.limit]

    if args.asr == "gold" and args.split != "train":
        raise SystemExit("--asr gold needs train transcripts")
    asr = None if args.asr == "gold" else Whisper(args.asr)
    adapter = auto_adapter() if args.adapter == "auto" else args.adapter
    tokenizer, model = models.load_llm(args.llm, adapter)
    agent = Agent(tokenizer, model, catalog, args.max_new_tokens, args.max_steps, args.budget_s)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out / "submission.jsonl", "w", encoding="utf-8") as fout:
        for item in items:
            start = time.monotonic()
            env = tool_env(args.split, item["id"], root=root)  # exactly one per sample
            transcripts = prompts.gold_transcripts(item) if asr is None else asr.transcribe(item, root / args.split)
            asr_s = time.monotonic() - start
            stats = agent.run(env, prompts.build_messages(item, transcripts), prompts.tool_schemas(item, catalog),
                              start + args.budget_s)
            calls, state_hash = env.get_tool_calls(), env.get_state_hash()
            fout.write(json.dumps({"id": item["id"], "tool_calls": calls, "state_hash": state_hash}, ensure_ascii=False) + "\n")
            fout.flush()
            row = {"id": item["id"], "seconds": round(time.monotonic() - start, 2), "asr_seconds": round(asr_s, 2), **stats}
            if "label" in item:
                row["score"] = scorer.score_sample(calls, state_hash, item["label"]["tool_calls"],
                                                   scorer.gold_hash(tool_env, args.split, item, root), catalog)
            rows.append(row)
            print(json.dumps(row), flush=True)

    seconds = sorted(r["seconds"] for r in rows)
    metrics = {
        "split": args.split, "samples": len(rows), "llm": args.llm, "asr": args.asr, "adapter": adapter,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seconds_mean": sum(seconds) / len(seconds), "seconds_max": seconds[-1],
        "over_30s": sum(s > 30 for s in seconds),
    }
    if rows and "score" in rows[0]:
        metrics["score"] = 100 * sum(r["score"] for r in rows) / len(rows)
    (out / "metrics.json").write_text(json.dumps({**metrics, "samples_detail": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(metrics), flush=True)
    return metrics


if __name__ == "__main__":
    main()
