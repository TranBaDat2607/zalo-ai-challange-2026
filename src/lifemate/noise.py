"""Make clean synthetic requests look like ASR output, using the word confusions of real transcripts.

Synthetic conversations have no audio. Without noise the LLM would see a cleaner kind of text than at inference, so their
requests get the same substitutions a real ASR made on train audio, at the same word error rate.
"""
import difflib
import random
import re
import unicodedata

_WORD = re.compile(r"[^\W_]+", re.U)


def _words(text: str) -> list:
    return _WORD.findall(unicodedata.normalize("NFC", text).lower())


class ConfusionNoise:
    def __init__(self, pairs: list, min_count: int = 1):
        """``pairs`` holds (reference, hypothesis) transcripts."""
        table, seen, errors, total = {}, {}, 0, 0
        for ref, hyp in pairs:
            a, b = _words(ref), _words(hyp)
            total += len(a)
            for w in a:
                seen[w] = seen.get(w, 0) + 1
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
                if op == "equal":
                    continue
                errors += max(i2 - i1, j2 - j1)
                if op == "replace":
                    for x, y in zip(a[i1:i2], b[j1:j2]):
                        table.setdefault(x, []).append(y)
                elif op == "delete":
                    for x in a[i1:i2]:
                        table.setdefault(x, []).append("")
        self.table = {w: v for w, v in table.items() if len(v) >= min_count}
        self.seen = seen
        self.wer = errors / max(total, 1)
        # Words never heard in train get the average error rate, as a random pick among similar-sounding confusions is not known.
        self.unknown_rate = self.wer

    def apply(self, text: str, rng: random.Random) -> str:
        out = []
        for word in _words(text):
            options = self.table.get(word)
            if options:
                rate = len(options) / max(self.seen.get(word, len(options)), len(options))
                if rng.random() < rate:
                    choice = rng.choice(options)
                    if choice:
                        out.append(choice)
                    continue
            elif word not in self.seen and rng.random() < self.unknown_rate and len(word) > 2:
                out.append(_blur(word, rng))
                continue
            out.append(word)
        return " ".join(out)


def _blur(word: str, rng: random.Random) -> str:
    """An unseen word: lose its tone mark or one letter, the commonest shape of an error on a name."""
    if rng.random() < 0.6:
        stripped = "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn")
        return unicodedata.normalize("NFC", stripped)
    i = rng.randrange(len(word))
    return word[:i] + word[i + 1:]
