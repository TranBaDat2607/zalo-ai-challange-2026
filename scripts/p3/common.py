"""Shared helpers of the plan 3 generators (scripts/p3/make_*.py): data, protected words, hearing noise, output files.

Every generator builds two files: <name>_full.jsonl from all of train, and <name>_fold0.jsonl from train without the 386
validation samples, with its hearing-noise table also learned without them. Rows are train --extra rows
({kind: conv, type, source, item, texts}); outputs/ is gitignored because they are derived from competition data.
"""
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from lifemate import data, prompts  # noqa: E402
from lifemate.noise import ConfusionNoise  # noqa: E402

OUT = REPO / "outputs" / "p3"
READINGS = REPO / "outputs" / "readings"
NUM_WORDS = {"không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "nhăm", "sáu", "bảy", "tám", "chín", "mười",
             "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "rưỡi", "nửa", "linh", "lẻ", "chục"}
_WORD = re.compile(r"[^\W_]+", re.U)


def load() -> dict:
    root = data.find_root("train")
    return {"rows": data.load_split("train", root), "catalog": data.load_catalog("train", root),
            "hold": data.id_set("splits"),
            "avg5": json.loads((READINGS / "avg5_train.json").read_text(encoding="utf-8"))}


def pools(d: dict) -> list:
    """[("full", all rows), ("fold0", rows outside the validation set)]."""
    return [("full", d["rows"]), ("fold0", [r for r in d["rows"] if r["id"] not in d["hold"]])]


def bare(word: str) -> str:
    """The word without tone marks and with đ as d."""
    s = "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def noise_from(rows: list, avg5: dict) -> ConfusionNoise:
    """Word confusions of the averaged reading against the gold text, on these rows' clips only. Only one-for-one
    substitutions (a replaced span as long as the span heard) and single dropped words count: longer replaced spans
    are aligned arbitrarily and would pair unrelated words ("giảm" -> "nhắn"); a pair also has to sound alike (half the
    letters shared once tone marks are gone: "muộn" -> "mượn", "vàng" -> "bằng")."""
    import difflib
    table, seen, errors, total = {}, {}, 0, 0
    for r in rows:
        for a, ref in prompts.gold_transcripts(r).items():
            if a not in avg5:
                continue
            x, y = [w.lower() for w in _WORD.findall(unicodedata.normalize("NFC", ref))], \
                   [w.lower() for w in _WORD.findall(unicodedata.normalize("NFC", avg5[a]))]
            total += len(x)
            for w in x:
                seen[w] = seen.get(w, 0) + 1
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=x, b=y, autojunk=False).get_opcodes():
                if op == "replace" and i2 - i1 == j2 - j1:
                    for u, v in zip(x[i1:i2], y[j1:j2]):
                        if difflib.SequenceMatcher(a=bare(u), b=bare(v)).ratio() >= 0.5:  # sounds alike
                            table.setdefault(u, []).append(v)
                            errors += 1
                elif op == "delete" and i2 - i1 == 1:
                    table.setdefault(x[i1], []).append("")
                    errors += 1
    return ConfusionNoise(table, seen, errors / max(total, 1))


def protected(row: dict) -> set:
    """Words that carry exact argument values: words of string arguments said as such, digits, number words."""
    low = row["audio_text"].lower()
    keep = set(NUM_WORDS)
    for call in row["label"]["tool_calls"]:
        for v in (call.get("arguments") or {}).values():
            if isinstance(v, str) and v.lower() in low:
                keep |= {w.lower() for w in _WORD.findall(v)}
    return keep


def noisy(text: str, noise: ConfusionNoise, rng: random.Random, keep: set) -> str:
    """``text`` as the ASR might hear it, leaving protected words and digits alone."""
    text = unicodedata.normalize("NFC", text)

    def one(m):
        w = m.group()
        return w if w.lower() in keep or any(c.isdigit() for c in w) else noise.word(w, rng)
    return " ".join(_WORD.sub(one, text).split())


def conv(kind: str, row: dict, texts: dict, item: dict = None, **extra) -> dict:
    return {"kind": "conv", "type": kind, "source": row["id"], **extra, "item": item or row, "texts": texts}


def write(name: str, rows: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows", flush=True)
