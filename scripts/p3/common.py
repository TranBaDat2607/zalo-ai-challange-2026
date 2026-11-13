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


# ------------------------------------------------------------------------- realistic hearing noise (13 Nov review)
# The first noise table's commonest confusions changed nothing a model needs to undo: particles swapped for each other
# (nhé/nha, nghe/nha), the same syllable with its tone mark placed elsewhere (huỷ/hủy, khoá/khóa), tôi/tui, dùm/giùm,
# dropped fillers; and it drew errors word by word, so 4+ errors per request (17.5 % of real latest readings) were rare
# (1.5 %). RealNoise keeps the confusions that change a word and draws the number of errors per request from the real
# readings' distribution of such errors.
PARTICLES = {"nhé", "nha", "nhá", "nghe", "nghen", "nhen", "hen", "ạ", "à", "á", "ha", "hả", "hở", "nhỉ", "hỉ", "nè",
             "đi", "đó", "đấy", "ấy", "vậy", "thế", "nhứt", "hông", "không", "chứ", "luôn", "với"}
SAME_WORD = [{"tôi", "tui"}, {"giúp", "giùm", "dùm", "hộ"}, {"không", "hông", "hổng", "hong"}, {"vậy", "dậy", "zậy"},
             {"gì", "chi"}, {"này", "nầy"}, {"nghìn", "ngàn"}, {"ơi", "ới"}]
DROP_OK = PARTICLES | {"cho", "em", "anh", "chị", "mình", "ơi", "cái", "thì", "là", "mà", "rồi", "nữa", "này"}
_TONES = {"̀", "́", "̉", "̃", "̣"}


def tones(word: str) -> tuple:
    return tuple(c for c in unicodedata.normalize("NFD", word) if c in _TONES)


def trivial_pair(u: str, v: str) -> bool:
    """A confusion that changes nothing the model has to undo."""
    if not v:
        return u in DROP_OK
    if bare(u) == bare(v) and tones(u) == tones(v):
        return True  # huỷ / hủy: one syllable, tone mark placed elsewhere
    if u in PARTICLES and v in PARTICLES:
        return True
    return any(u in g and v in g for g in SAME_WORD)


def _confusions(ref: str, hyp: str):
    """(one-for-one sound-alike substitutions, single drops) of hyp against ref, as (ref word, hyp word or '')."""
    import difflib
    x = [w.lower() for w in _WORD.findall(unicodedata.normalize("NFC", ref))]
    y = [w.lower() for w in _WORD.findall(unicodedata.normalize("NFC", hyp))]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=x, b=y, autojunk=False).get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            out += [(u, v) for u, v in zip(x[i1:i2], y[j1:j2])
                    if difflib.SequenceMatcher(a=bare(u), b=bare(v)).ratio() >= 0.5]
        elif op == "delete" and i2 - i1 == 1:
            out.append((x[i1], ""))
    return x, out


class RealNoise:
    def __init__(self, table: dict, rate: dict, k_dist: list):
        self.table, self.rate, self.k_dist = table, rate, k_dist  # k_dist[k] = share of latest readings with k errors

    def k(self, rng: random.Random, at_least: int = 0) -> int:
        ks = [(k, p) for k, p in enumerate(self.k_dist) if k >= at_least and p > 0]
        x, acc = rng.random() * sum(p for _, p in ks), 0.0
        for k, p in ks:
            acc += p
            if x <= acc:
                return k
        return ks[-1][0]

    def apply(self, text: str, rng: random.Random, keep: set, at_least: int = 0) -> str:
        """``text`` with k meaningful confusions (k from the real distribution, >= at_least when there are enough
        candidate words), never on protected words or digits."""
        text = unicodedata.normalize("NFC", text)
        ms = list(_WORD.finditer(text))
        cand = [i for i, m in enumerate(ms) if m.group().lower() in self.table and m.group().lower() not in keep
                and not any(c.isdigit() for c in m.group())]
        k = min(self.k(rng, at_least), len(cand))
        chosen = set()
        weights = {i: self.rate.get(ms[i].group().lower(), 0.01) for i in cand}
        while len(chosen) < k:
            left = [i for i in cand if i not in chosen]
            x, acc = rng.random() * sum(weights[i] for i in left), 0.0
            for i in left:
                acc += weights[i]
                if x <= acc:
                    chosen.add(i)
                    break
        out, last = [], 0
        for i, m in enumerate(ms):
            if i not in chosen:
                continue
            w = m.group()
            v = rng.choice(self.table[w.lower()])
            v = v.capitalize() if v and w[0].isupper() else v
            out.append(text[last:m.start()] + v)
            last = m.end()
        out.append(text[last:])
        return " ".join("".join(out).split())


def real_noise_from(rows: list, avg5: dict) -> RealNoise:
    """RealNoise learned on these rows: meaningful confusions of the averaged reading (all clips) and the number of
    such errors per latest request."""
    table, errs, seen, ks = {}, {}, {}, []
    for r in rows:
        for a, ref in prompts.gold_transcripts(r).items():
            if a not in avg5:
                continue
            x, conf = _confusions(ref, avg5[a])
            for w in x:
                seen[w] = seen.get(w, 0) + 1
            good = [(u, v) for u, v in conf if not trivial_pair(u, v)]
            for u, v in good:
                table.setdefault(u, []).append(v)
                errs[u] = errs.get(u, 0) + 1
            if a == r["audio"]:
                ks.append(len(good))
    hist = [0] * (min(max(ks), 8) + 1)
    for k in ks:
        hist[min(k, 8)] += 1
    rate = {u: errs[u] / max(seen.get(u, 1), errs[u]) for u in table}
    return RealNoise(table, rate, [h / len(ks) for h in hist])


def match_case(variant: str, sources: list, calls: list) -> str:
    """A string argument value copied into ``variant`` with the label's capital first letter ("nhắc anh Đem máy sấy")
    goes back to how the request said it ("đem máy sấy"): the capital is no ASR output and would point at the value."""
    for c in calls:
        for v in (c.get("arguments") or {}).values():
            if isinstance(v, str) and len(v) >= 2 and v[0].isupper() and v in variant:
                low = v[0].lower() + v[1:]
                if any(low in s and v not in s for s in sources):
                    variant = re.sub(rf"(?<=[^\s.!?…])(\s+){re.escape(v)}", lambda m: m.group(1) + low, variant)
    return variant


def _spelling_key(w: str) -> tuple:
    n = unicodedata.normalize("NFD", w.lower())
    return "".join(c for c in n if c not in _TONES), tuple(c for c in n if c in _TONES)


def spelling_forms(rows: list, avg5: dict) -> dict:
    """{word: the data's spelling} for words Gemini writes with the tone mark on another vowel (hòa / hoà): where the
    gold requests and the averaged readings use one placement >= 90 % of the time and the other <= 10 %."""
    from collections import Counter, defaultdict
    f = defaultdict(Counter)
    for t in [r["audio_text"] for r in rows] + list(avg5.values()):
        for w in _WORD.findall(unicodedata.normalize("NFC", t).lower()):
            f[_spelling_key(w)][w] += 1
    out = {}
    for c in f.values():
        if len(c) < 2:
            continue
        dom, n = c.most_common(1)[0]
        tot = sum(c.values())
        if n >= 0.9 * tot:
            out |= {w: dom for w in c if w != dom}
    return out


def match_spelling(variant: str, sources: list, calls: list, forms: dict) -> str:
    """Gemini's tone-mark placement (điều hòa, hóa đơn, xóa) back to the data's (hoà, hoá, xoá), the form the speech
    model writes; a spelling the request itself or a call argument uses is kept."""
    keep = " ".join(sources + [json.dumps(calls, ensure_ascii=False)]).lower()

    def fix(m):
        w = m.group()
        dom = forms.get(w.lower())
        if not dom or re.search(rf"(?<![\wÀ-ỹ]){re.escape(w.lower())}(?![\wÀ-ỹ])", keep):
            return w
        return dom.capitalize() if w[0].isupper() else dom
    return _WORD.sub(fix, unicodedata.normalize("NFC", variant))
