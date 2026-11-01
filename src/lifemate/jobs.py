"""Run one chain of module commands per GPU inside a single kernel, because Kaggle runs one T4x2 session at a time.

    python -m lifemate.jobs --out /kaggle/working --plan '{"0": [["transcribe", "--out", "{out}/asr"]], "1": [...]}'

Each command is a module under lifemate plus its arguments; "{out}" expands to --out. A failing command stops only the
dependent steps of its own GPU's chain, so one bad experiment does not cost the other GPU's results.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def run_chain(gpu: str, chain: list, out: str, results: dict) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    results[gpu] = []
    failed = False
    for command in chain:
        module, *args = command
        independent = module.startswith("?")  # "?module" runs even if an earlier step of the chain failed
        module = module.lstrip("?")
        if failed and not independent:
            print(f"[gpu{gpu}] skip {module}: an earlier step failed", flush=True)
            continue
        argv = [sys.executable, "-m", f"lifemate.{module}"] + [a.replace("{out}", out) for a in args]
        started = time.monotonic()
        print(f"[gpu{gpu}] start {module} {' '.join(args)}", flush=True)
        code = subprocess.run(argv, env=env).returncode
        minutes = round((time.monotonic() - started) / 60, 1)
        print(f"[gpu{gpu}] done {module} exit={code} after {minutes} min", flush=True)
        results[gpu].append({"module": module, "exit": code, "minutes": minutes})
        failed = bool(code)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", required=True, help='JSON: {"gpu index": [[module, arg, ...], ...]}')
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan)
    results = {}
    threads = [threading.Thread(target=run_chain, args=(gpu, chain, args.out, results)) for gpu, chain in plan.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (Path(args.out) / "jobs.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results), flush=True)
    if any(step["exit"] for chain in results.values() for step in chain):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
