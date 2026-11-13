"""T6 of improvment_plan3.md: more synthetic conversations for the public-only apps, from scripts/make_synth.py.

    python scripts/p3/make_t6.py --per-scenario 45 --seed 7     # outputs/p3/t6_full.jsonl, t6_fold0.jsonl

make_synth.py writes requests and app data from the public tool catalog only (no public sample, no *_environment/)
and runs the calls through the organisers' simulator, so every result is real (gate G1). A new seed gives new entities,
numbers, days and phrasings of the same 47 scenarios. Conversations whose request text is already in the bundled
synth_samples.jsonl (trained by the recipe) or earlier in this file are dropped. Every clip is heard through RealNoise
(simulated readings, as T2b), after its numbers are written as the speech model writes them (asr_numbers: digits before
"triệu", "phút", "độ" about as often as avg5 writes them, counts such as "hai vé" in words). None of these apps is held out, so the fold-0 file differs only in its noise table (learned without
the validation clips).
"""
import argparse
import json
import random
import re
import subprocess
import sys

import common
from lifemate.drills import DIGIT_SHARE, parse_number, say_number

NUMW = r"(?:không|một|mốt|hai|ba|bốn|tư|năm|lăm|nhăm|sáu|bảy|tám|chín|mười|mươi|trăm|linh|lẻ|chục)"
UNIT = (r"(?:nghìn|ngàn|triệu|giờ|phút|độ|phần trăm|tiếng|chỗ|vé|cái|chiếc|gói|hộp|khay|ký|kg|chai|lít|lon|lốc|bó|"
        r"túi|vỉ|quả|trái|hũ|bịch|thùng|cổ phiếu|cuốn|người|đêm|ngày|lần|phần|suất|bộ|đôi|con|xuất)")
SPAN = re.compile(rf"(?<![\wÀ-ỹ.,])(\d+|{NUMW}(?:\s+{NUMW})*)\s+({UNIT})(?![\wÀ-ỹ])", re.I)

RAW = common.OUT / "t6_raw.jsonl"


def asr_numbers(text: str, rng: random.Random) -> str:
    """Numbers before a unit as the averaged speech model writes them: digits with DIGIT_SHARE[unit] (measured on
    avg5_train), else words; units outside the table are counts ("hai vé", "ba khay"), which it writes in words."""
    def one(m):
        num, unit = m.group(1), m.group(2)
        try:
            n = parse_number(num.lower())
        except Exception:  # noqa: BLE001
            return m.group(0)
        if n is None or n >= 1000 or (num.isdigit() and str(n) != num):
            return m.group(0)
        share = DIGIT_SHARE.get(unit.lower(), 0.0)
        said = str(n) if rng.random() < share else (num if not num.isdigit() else say_number(n, rng, unit_follows=True))
        return f"{said} {unit}"
    return SPAN.sub(one, text)


KIN = r"(?:em|anh|chị|cô|chú|bác|con|cháu)"


def address_clash(text: str) -> bool:
    """The template's speaker calls the assistant by the word it uses for itself ("tìm hộ em ... nhé em", "Em ơi, tìm
    hộ em ..."): no real request does that (13 Nov T6 review: ~30 rows)."""
    t = text.lower()
    selves = set(re.findall(rf"(?<![\wÀ-ỹ])(?:giùm|giúp|hộ|dùm)\s+({KIN})(?![\wÀ-ỹ])", t))
    called = set(re.findall(rf"^(?:\W*(?:ờ|à|này|ơi)\W+)?({KIN})\s+ơi", t))
    called |= set(re.findall(rf"(?:nhé|nha|hen|nghe|nhen|đi|với)\s+({KIN})\W*$", t))
    return bool(selves & called)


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
    clash = [r for r in kept if any(address_clash(t) for t in common.prompts.gold_transcripts(r).values())]
    kept = [r for r in kept if r not in clash]
    print(json.dumps({"address_clash_dropped": len(clash), "kept": len(kept)}))
    for name, rows in common.pools(d):
        noise = common.real_noise_from(rows, d["avg5"])  # simulated readings, as T2b/T7/T9
        forms = common.spelling_forms(rows, d["avg5"])
        out = []
        for r in kept:
            keep = common.protected(r)
            rng = random.Random(f"{args.seed}:{r['id']}")
            out.append(common.conv("T6", r, {a: noise.apply(asr_numbers(common.match_spelling(t, [], r["label"]["tool_calls"], forms), rng), rng, keep)
                                             for a, t in common.prompts.gold_transcripts(r).items()}))
        common.write(f"t6_{name}", out)


if __name__ == "__main__":
    main()
