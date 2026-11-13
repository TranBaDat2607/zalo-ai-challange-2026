"""T2b of improvment_plan3.md: train samples heard through the measured word confusions (synthetic hearing noise).

    python scripts/p3/make_t2b.py --per-sample 1     # outputs/p3/t2b_full.jsonl, t2b_fold0.jsonl

Each clip's gold text gets the substitutions and drops the averaged reading made on train audio (common.RealNoise
learned from gold vs avg5_train.json, the fold-0 table without the validation clips): only confusions that change a
word (no particle swaps, tone-mark placement, tôi/tui...), each word misheard at its measured rate times a per-request
difficulty; up to 6 simulations per sample, the first that changes the latest request is kept, so requests real readings
rarely get wrong are often left out. The history shows the real averaged readings. Words of exact argument values,
digits and number words are never changed (gate G2). A variant must change the latest request and differ from its
real readings, so it adds something T2a does not have. The gold calls stay as they are.
"""
import argparse
import json
import random

import common

SINGLES = ["avg5", "medium", "medium10", "b", "s2027", "s2028"]


def build(rows: list, noise, readings: dict, avg5: dict, per: int, seed: int) -> tuple:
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
            # the history as the speech model heard it (avg5, what the test shows); the latest request simulated
            texts = {a: avg5[a] for a in clips if a != r["audio"]}
            texts[r["audio"]] = noise.apply(clips[r["audio"]], rng, keep)
            if texts[r["audio"]] in known:  # unchanged or a real reading: no new hearing, try again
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
        noise = common.real_noise_from(rows, d["avg5"])
        out, failed = build(rows, noise, readings, d["avg5"], args.per_sample, args.seed)
        common.write(f"t2b_{name}", out)
        print(json.dumps({"pool": name, "k_dist": [round(p, 3) for p in noise.k_dist],
                          "samples_short_of_variants": failed}))


if __name__ == "__main__":
    main()
