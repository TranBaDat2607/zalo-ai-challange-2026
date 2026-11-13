"""T2b of improvment_plan3.md: train samples heard through the measured word confusions (synthetic hearing noise).

    python scripts/p3/make_t2b.py --per-sample 1     # outputs/p3/t2b_full.jsonl, t2b_fold0.jsonl

Each clip's gold text gets the substitutions and drops the averaged reading made on train audio (common.RealNoise
learned from gold vs avg5_train.json, the fold-0 table without the validation clips): only confusions that change a
word (no particle swaps, tone-mark placement, tôi/tui...), the number of errors in the latest request drawn from the
real readings' distribution given at least one (13 Nov review: the old table's draws were mostly trivial, 1 per row). Words of exact argument values,
digits and number words are never changed (gate G2). A variant must change the latest request and differ from its
real readings, so it adds something T2a does not have. The gold calls stay as they are.
"""
import argparse
import json
import random

import common

SINGLES = ["avg5", "medium", "medium10", "b", "s2027", "s2028"]


def build(rows: list, noise, readings: dict, per: int, seed: int) -> tuple:
    out, failed = [], 0
    for r in rows:
        clips = common.prompts.gold_transcripts(r)
        keep = common.protected(r)
        known = {readings[n].get(r["audio"]) for n in SINGLES} | {r["audio_text"]}
        got = 0
        for attempt in range(per * 6):
            if got == per:
                break
            rng = random.Random(f"{seed}:{r['id']}:{attempt}")
            texts = {a: (noise.apply(t, rng, keep, at_least=1) if a == r["audio"] else noise.apply(t, rng, keep))
                     for a, t in clips.items()}
            if texts[r["audio"]] in known:
                continue
            known.add(texts[r["audio"]])
            out.append(common.conv("T2b", r, texts))
            got += 1
        failed += got < per
    return out, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sample", type=int, default=1)
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()
    d = common.load()
    readings = {n: json.loads((common.READINGS / f"{n}_train.json").read_text(encoding="utf-8")) for n in SINGLES}
    for name, rows in common.pools(d):
        noise = common.real_noise_from(rows, d["avg5"])  # latest request: >= 1 error, k from the real distribution
        out, failed = build(rows, noise, readings, args.per_sample, args.seed)
        common.write(f"t2b_{name}", out)
        print(json.dumps({"pool": name, "k_dist": [round(p, 3) for p in noise.k_dist],
                          "samples_short_of_variants": failed}))


if __name__ == "__main__":
    main()
