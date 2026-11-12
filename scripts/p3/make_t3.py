"""T3 of improvment_plan3.md: tool-choice drills (prompts.encode_tool_pack), first tool of a request in a real context.

    python scripts/p3/make_t3.py --packs 1200 --per-pack 5     # outputs/p3/t3_full.jsonl, t3_fold0.jsonl

A pack takes one sample's context (time, profile, installed apps: the tool list as a real prompt shows it) and asks
for the first tool of several requests. Requests come from train samples without history (their first call needs no
earlier turn) and from the bundled synthetic conversations of the public-only apps (synth_samples.jsonl, written by
scripts/make_synth.py from the public catalog only). In scope: every app the request's calls use is installed; the
answer is the gold first call. Out of scope (~12 %): a one-app request (T5's rule: no "nếu") whose app and stand-ins
are all missing; the answer is "none". Requests whose first call is an ask are left out.

Each request is shown in one of its readings (train: avg5, medium, medium10, b, s2027, s2028; synthetic: T2b's
hearing noise), and every (reading, answer) pair is used once, so no drill repeats. Tools are drawn rarest first, so
frequent tools do not crowd out the rest (gate G7). When T7 has been collected, its kept variants of a train request
join the readings (heard through the same noise).
The fold-0 file leaves out the validation samples and removes the six held-out apps from every context.
"""
import argparse
import copy
import json
import random
import re
from collections import Counter, defaultdict

import common
from make_t5 import group_of

READS = ["avg5", "medium", "medium10", "b", "s2027", "s2028"]
SYNTH = common.REPO / "src" / "lifemate" / "synth_samples.jsonl"


def apps_of(row: dict) -> set:
    return {c["name"].split(".")[0] for c in row["label"]["tool_calls"]} - {"sys"}


def paraphrases() -> dict:
    """{sample id: [kept T7 variants]} when scripts/t7/agy_paraphrase.py collect has run."""
    path = common.OUT / "t7" / "paraphrases.jsonl"
    out = defaultdict(list)
    if path.exists():
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            if r["ok"]:
                out[r["id"]].append(r["text"])
    return out


def requests(rows: list, synth: list, readings: dict, noise, seed: int) -> list:
    """[(text, tool, apps, one_app_ok)] of every usable request reading (and T7 variants, heard through the noise)."""
    out, para = [], paraphrases()
    for r in rows + synth:
        calls = r["label"]["tool_calls"]
        if r["history"] or not calls or calls[0]["name"].startswith("sys."):
            continue
        apps = apps_of(r)
        single = len(apps - {"contacts"}) == 1 and not re.search(r"(?<![\wÀ-ỹ])nếu(?![\wÀ-ỹ])", r["audio_text"].lower())
        if r["id"].startswith("synth"):
            keep = common.protected(r)
            texts = {common.noisy(r["audio_text"], noise, random.Random(f"{seed}:{r['id']}:{k}"), keep) for k in range(3)}
        else:
            texts = {readings[n][r["audio"]] for n in READS}
            keep = common.protected(r)
            texts |= {common.noisy(v, noise, random.Random(f"{seed}:{r['id']}:p{k}"), keep) for k, v in enumerate(para[r["id"]])}
        out += [(t, calls[0]["name"], apps, single) for t in sorted(texts)]
    return out


def build(rows: list, synth: list, contexts: list, readings: dict, noise, args, held: set) -> tuple:
    rng = random.Random(args.seed)
    pool = requests(rows, synth, readings, noise, args.seed)
    rng.shuffle(pool)
    by_tool = defaultdict(list)
    for q in pool:
        by_tool[q[1]].append(q)
    used_tool = Counter()
    packs, nones = [], 0
    for _ in range(args.packs):
        ctx = copy.deepcopy(rng.choice(contexts))
        for app in held:
            ctx["installed_apps"].pop(app, None)
        installed = set(ctx["installed_apps"])
        drills = []
        if rng.random() < 0.6:  # one out-of-scope request in most packs
            for tool in sorted(by_tool, key=lambda t: used_tool[t]):
                q = next((q for q in by_tool[tool] if q[3] and not (group_of(next(iter(q[2] - {"contacts"}))) & installed)), None)
                if q:
                    by_tool[tool].remove(q)
                    drills.append({"text": q[0], "tool": "none"})
                    nones += 1
                    break
        for tool in sorted(by_tool, key=lambda t: (used_tool[t], rng.random())):
            if len(drills) >= args.per_pack:
                break
            q = next((q for q in by_tool[tool] if q[2] <= installed), None)
            if q:
                by_tool[tool].remove(q)
                drills.append({"text": q[0], "tool": q[1]})
                used_tool[tool] += 1
        if len(drills) < 3:
            continue
        rng.shuffle(drills)
        packs.append({"kind": "tools", "type": "T3", "pack": {"context": ctx, "drills": drills}})
    total = sum(used_tool.values())
    return packs, {"packs": len(packs), "drills": total + nones, "none": nones, "tools": len(used_tool),
                   "under_5": sorted(t for t, n in used_tool.items() if n < 5),
                   "top_share": round(max(used_tool.values()) / max(total, 1), 3) if used_tool else 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", type=int, default=1200)
    ap.add_argument("--per-pack", type=int, default=5)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()
    d = common.load()
    readings = {n: json.loads((common.READINGS / f"{n}_train.json").read_text(encoding="utf-8")) for n in READS}
    synth = [json.loads(line) for line in SYNTH.read_text(encoding="utf-8").splitlines() if line.strip()]
    held_apps = set(json.loads((common.REPO / "src" / "lifemate" / "splits.json").read_text())["held_apps"])
    for name, rows in common.pools(d):
        held = held_apps if name == "fold0" else set()
        noise = common.noise_from(rows, d["avg5"])
        contexts = [r["context"] for r in rows + synth]
        rows_ok = [r for r in rows if not apps_of(r) & held]
        packs, report = build(rows_ok, synth, contexts, readings, noise, args, held)
        common.write(f"t3_{name}", packs)
        print(json.dumps({"pool": name, **report}, ensure_ascii=False))


if __name__ == "__main__":
    main()
