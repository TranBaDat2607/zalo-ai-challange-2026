from lifemate.infer import parse_calls

CATALOG = {"a.b": {"parameters": {"properties": {
    "id": {"type": "string"}, "n": {"type": "integer"}, "xs": {"type": "array"}}}}}


def test_xml_form_uses_schema_types():
    text = ("<think>\n\n</think>\n\n<tool_call>\n<function=a.b>\n<parameter=id>\n0123\n</parameter>\n"
            "<parameter=n>\n5\n</parameter>\n<parameter=xs>\n[\"x\"]\n</parameter>\n</function>\n</tool_call><|im_end|>")
    assert parse_calls(text, CATALOG) == [{"name": "a.b", "arguments": {"id": "0123", "n": 5, "xs": ["x"]}}]


def test_xml_form_without_arguments():
    assert parse_calls("<tool_call>\n<function=a.b>\n</function>\n</tool_call>", CATALOG) == [{"name": "a.b", "arguments": {}}]


def test_json_form():
    assert parse_calls('<tool_call>{"name": "a.b", "arguments": {"n": 1}}</tool_call>', CATALOG) == [{"name": "a.b", "arguments": {"n": 1}}]


def test_no_call_and_malformed():
    assert parse_calls("Đã xử lý.<|im_end|>", CATALOG) == []
    assert parse_calls("<tool_call>{oops</tool_call>", CATALOG) == []
