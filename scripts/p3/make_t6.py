"""T6 of improvment_plan3.md: more synthetic conversations for the public-only apps, from scripts/make_synth.py.

    python scripts/p3/make_t6.py --per-scenario 45 --seed 7     # outputs/p3/t6_full.jsonl, t6_fold0.jsonl

make_synth.py writes requests and app data from the public tool catalog only (no public sample, no *_environment/)
and runs the calls through the organisers' simulator, so every result is real (gate G1). A new seed gives new entities,
numbers, days and phrasings of the same 47 scenarios. Conversations whose request text is already in the bundled
synth_samples.jsonl (trained by the recipe) or earlier in this file are dropped. Every clip is heard through T2b's
hearing noise. None of these apps is held out, so the fold-0 file differs only in its noise table (learned without
the validation clips).
"""
import argparse
import json
import random
import subprocess
import sys

import common

RAW = common.OUT / "t6_raw.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scenario", type=int, default=45)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    common.OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(common.REPO / "scripts" / "make_synth.py"), "--per-scenario", str(args.per_scenario),
                    "--seed", str(args.seed), "--out", str(RAW)], check=True)
    bundled = {json.loads(line)["audio_text"] for line in (common.REPO / "src" / "lifemate" / "synth_samples.jsonl")
               .read_text(encoding="utf-8").splitlines() if line.strip()}
    raw = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen, kept = set(bundled), []
    for k, r in enumerate(raw):
        if r["audio_text"] in seen:
            continue
        seen.add(r["audio_text"])
        sid = f"t6_{k:05d}"
        for t in r["history"]:
            if t["role"] == "user":
                t["audio"] = t["audio"].replace(r["id"], sid)
        r["audio"], r["id"] = r["audio"].replace(r["id"], sid), sid
        kept.append(r)
    print(json.dumps({"made": len(raw), "kept": len(kept), "dropped_repeats": len(raw) - len(kept)}))
    d = common.load()
    for name, rows in common.pools(d):
        noise = common.noise_from(rows, d["avg5"])
        out = []
        for r in kept:
            keep = common.protected(r)
            rng = random.Random(f"{args.seed}:{r['id']}")
            out.append(common.conv("T6", r, {a: common.noisy(t, noise, rng, keep) for a, t in common.prompts.gold_transcripts(r).items()}))
        common.write(f"t6_{name}", out)


if __name__ == "__main__":
    main()
