import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "lifemate"


def _load(name):
    """The prompt and parsing code needs no torch, so load it directly and keep these tests fast on any machine."""
    spec = importlib.util.spec_from_file_location(f"lifemate.{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _infer():
    import sys
    import types
    pkg = sys.modules.setdefault("lifemate", types.ModuleType("lifemate"))
    pkg.__path__ = [str(ROOT)]
    return importlib.import_module("lifemate.infer")


import importlib  # noqa: E402


def test_parse_call_with_and_without_closing_tag():
    infer = _infer()
    assert infer.parse_call('<tool_call>\n{"name":"a.b","arguments":{"n":1}}\n</tool_call><|im_end|>') == ("a.b", {"n": 1})
    assert infer.parse_call('<tool_call>\n{"name":"a.b","arguments":{}}') == ("a.b", {})


def test_parse_call_rejects_text_and_malformed():
    infer = _infer()
    assert infer.parse_call("Xong.<|im_end|>") is None
    assert infer.parse_call("<tool_call>{oops</tool_call>") is None


def test_tidy_sorts_missing_info_params():
    infer = _infer()
    assert infer.tidy("sys.ask_missing_info", {"tool_name": "a.b", "params": ["z", "a"]})["params"] == ["a", "z"]
    assert infer.tidy("a.b", {"params": ["z", "a"]})["params"] == ["z", "a"]


def test_tool_line_is_compact_and_keeps_requirements():
    prompts = _load("prompts")
    tool = {"name": "sms.send", "description": "Gửi SMS", "parameters": {
        "properties": {"contact_id": {"type": "string", "description": "ID liên hệ"}, "n": {"type": "integer"},
                       "mode": {"type": "string", "enum": ["a", "b"]},
                       "when": {"type": "string", "description": "ISO-8601 đầy đủ giây và offset múi giờ, ví dụ x"}},
        "required": ["n"], "x-one-of": [["contact_id"], ["when"]]}}
    assert prompts.tool_line(tool) == ("sms.send(contact_id (ID liên hệ), n*:int, mode:a|b, when:datetime) - Gửi SMS"
                                       " Bắt buộc một trong: contact_id / when.")


def test_step_text_is_a_prefix_of_the_next_prompt():
    prompts = _load("prompts")
    step = prompts.step_text("a.b", {"x": "é"}, {"ok": True})
    assert step.startswith(prompts.GEN_PREFIX + '<tool_call>\n{"name":"a.b","arguments":{"x":"é"}}\n</tool_call><|im_end|>\n')
    assert step.endswith('</tool_response><|im_end|>\n')
