"""Worked notes: where the note sits in the training text, and the first turn's token limit at inference."""
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _item():
    return {"id": "train_9999", "audio": "a.wav", "audio_text": "Bật đèn phòng khách", "history": [],
            "context": {"current_time": "2026-11-07T09:00:00+07:00", "user_profile": {}, "installed_apps": {
                "smart_home": {"tools": ["smart_home.get_status"]}}},
            "label": {"tool_calls": [{"name": "smart_home.get_status", "arguments": {}}],
                      "tool_results": [{"ok": True, "devices": []}]}}


def _catalog():
    return {"smart_home.get_status": {"name": "smart_home.get_status", "description": "Trạng thái", "kind": "read",
                                      "parameters": {"properties": {}}},
            "sys.ask_missing_info": {"name": "sys.ask_missing_info", "description": "Hỏi", "kind": "meta",
                                     "parameters": {"properties": {}}}}


def _decode(ids):
    return "".join(chr(i) for i in ids)


def test_note_follows_the_restated_request_and_is_trained():
    from lifemate import prompts
    tok = lambda t: [ord(c) for c in t]  # noqa: E731
    item, catalog = _item(), _catalog()
    texts = {"a.wav": "bật đèn phòng khác"}
    ids0, labels0 = prompts.encode_conversation(item, texts, catalog, tok, denoise=True)
    ids1, labels1 = prompts.encode_conversation(item, texts, catalog, tok, denoise=True, note="Cần device_id: smart_home.get_status.")
    text1 = _decode(ids1)
    assert "<think>\nBật đèn phòng khách\nCần device_id: smart_home.get_status.\n</think>\n\n<tool_call>" in text1
    trained = _decode([i for i, l in zip(ids1, labels1) if l != -100])
    assert trained.startswith("Bật đèn phòng khách\nCần device_id")
    # without a note nothing changes, and the note adds exactly its own text plus one newline
    assert len(ids1) - len(ids0) == len("\nCần device_id: smart_home.get_status.")
    assert _decode(ids0) == text1.replace("\nCần device_id: smart_home.get_status.", "")
    # without denoise the note is ignored (there is no think block to hold it)
    ids2, _ = prompts.encode_conversation(item, texts, catalog, tok, denoise=False, note="x")
    ids3, _ = prompts.encode_conversation(item, texts, catalog, tok, denoise=False)
    assert ids2 == ids3


def test_note_is_renamed_with_masked_tool_names():
    import random
    from lifemate import prompts
    tok = lambda t: [ord(c) for c in t]  # noqa: E731
    item, catalog = _item(), _catalog()
    rename = prompts.renamer(prompts.masked_names(item, catalog, random.Random(1)))
    ids, _ = prompts.encode_conversation(item, {"a.wav": "x"}, catalog, tok, denoise=True, rename=rename,
                                         note="Đọc smart_home.get_status trước.")
    assert "smart_home.get_status" not in _decode(ids)


class _LimitGen:
    """Records the token limit of each generate() call; the first turn carries a note before its call."""
    max_new_tokens = 256
    stop_id = -1

    def __init__(self, turns):
        self.turns, self.limits = list(turns), []
        self.tokenizer = self

    def encode(self, text):
        return [0] * len(text)

    def decode(self, ids, skip_special_tokens=False):
        return self._last

    def generate(self, ids, cache, fed, limit=0):
        self.limits.append(limit)
        self._last = self.turns.pop(0)
        return [1, self.stop_id], cache, fed


class _Env:
    def __init__(self):
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": True, "error": None}

    def call(self, name, arguments):
        self.calls.append(name)
        return {"ok": True}


def _call(name, **arguments):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


def test_first_turn_gets_its_own_token_limit():
    infer = importlib.import_module("lifemate.infer")
    first = "Bật đèn\nCần device_id: smart_home.get_status rồi smart_home.light_set.\n</think>\n\n" + _call("smart_home.get_status")
    gen = _LimitGen([first, _call("smart_home.light_set", device_id="l1"), "Xong."])
    env = _Env()
    stats = infer.run_agent(gen, env, "prompt", time.monotonic() + 60, 8, denoise=True, first_tokens=512)
    assert env.calls == ["smart_home.get_status", "smart_home.light_set"]
    assert gen.limits == [512, 0, 0] and stats["stop"] == "done"
    gen = _LimitGen([_call("smart_home.get_status"), "Xong."])  # without first_tokens every turn uses the default
    infer.run_agent(gen, _Env(), "prompt", time.monotonic() + 60, 8, denoise=True)
    assert gen.limits == [0, 0]
