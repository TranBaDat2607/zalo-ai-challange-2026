"""The prompt of one sample, written by hand as ChatML so that it is compact and token-prefix stable.

Inference and training share these functions so that the prompt cannot drift. A conversation is a list of segments
``(role, text, trainable)``; the agent loop appends to it, the trainer sets labels on the trainable ones.
"""
import json
import re
from datetime import datetime, timedelta

GEN_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
# With denoising, the first turn opens its think block and first restates what the user really said.
THINK_OPEN = "<|im_start|>assistant\n<think>\n"
THINK_CLOSE = "\n</think>\n\n"
END = "<|im_end|>\n"
DONE = "Xong."
_WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
_SHORT_DAYS = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
_ID_SOURCE = re.compile(r"^ID [^,]*, lấy từ ")  # "ID thiết bị, lấy từ smart_home.get_status" -> "từ smart_home.get_status"

SYSTEM = """Bạn là trợ lý giọng nói tiếng Việt, xử lý yêu cầu MỚI NHẤT của người dùng bằng cách gọi tool. Lời người dùng đến từ nhận dạng giọng nói nên có thể sai chính tả, sai dấu, thiếu chữ: hãy đoán đúng ý từ ngữ cảnh.

Mỗi lượt trả lời đúng một lời gọi tool:
<tool_call>
{"name":"app.tool","arguments":{...}}
</tool_call>
Khi không cần gọi thêm tool nào nữa, trả lời đúng một chữ: Xong.

Quy tắc:
- Chỉ gọi tool trong danh sách. Mọi lời gọi đều được chấm: thừa hay thiếu đều mất điểm, nên chỉ gọi đúng những gì cần.
- Tool ghi cần ID (thiết bị, liên hệ, người nhận, hoá đơn, quán...) thì gọi tool đọc tương ứng trước để lấy ID, trừ khi ID đã có trong lịch sử. Tool đọc gọi không tham số lọc, trừ khi tham số đó bắt buộc hoặc người dùng chỉ rõ.
- Thông tin đã có trong lịch sử hội thoại (kết quả tool, lời trợ lý) thì dùng lại, không gọi lại tool đọc.
- Yêu cầu có điều kiện ("nếu... thì..."): gọi tool đọc để kiểm tra điều kiện, rồi chỉ làm nhánh đúng; không đúng và không có nhánh khác thì dừng.
- Chuyển khoản ngân hàng: gọi banking.get_balance, banking.list_beneficiaries (nếu chưa có) rồi banking.transfer. Thanh toán hoá đơn: bill_payment.list_bills rồi bill_payment.pay.
- Thiếu tham số bắt buộc mà không suy ra được, hoặc tìm ra nhiều kết quả trùng khớp không phân biệt được (ví dụ hai liên hệ cùng tên) thì gọi sys.ask_missing_info với tool_name là tool định gọi và params là tên các tham số còn thiếu xếp theo bảng chữ cái, rồi dừng. Không tự đoán.
- Không có app nào đã cài xử lý được yêu cầu, chỉ là trò chuyện, hoặc người dùng rút lại yêu cầu: không gọi tool nào, trả lời Xong.
- Người dùng tự sửa lời ("à không", "à thôi") thì làm theo ý sau cùng.
- Thời gian dạng ISO-8601 đầy đủ giây và offset, ví dụ 2026-11-11T05:30:00+07:00. Tiền và số lượng là số nguyên ("một triệu hai" = 1200000, "năm trăm rưỡi" = 550000).
- Tên liên hệ khi tìm kiếm viết đúng tên riêng như trong danh bạ (ví dụ "Sếp Dũng", "Bố", "Cô giáo Mai"), không kèm "anh/chị" nếu đó không phải một phần của tên.
- Giữ nội dung tin nhắn, nhắc việc, ghi chú ngắn gọn và sát lời người dùng; không thêm phần lịch sự của lời nhờ ("giúp tôi", "nhé")."""


def _short_type(name: str, spec: dict) -> str:
    """One parameter as compact text. Repeated boilerplate descriptions collapse into a type tag."""
    kind = spec.get("type")
    desc = spec.get("description", "") or ""
    tag = {"integer": "int", "number": "num", "boolean": "bool", "array": "list"}.get(kind, "")
    if "ISO-8601" in desc:
        tag = "datetime"
        desc = desc.split(";", 1)[1].strip() if ";" in desc else ""
    elif desc.startswith("YYYY-MM-DD"):
        tag, desc = "date", ""
    elif "Số nguyên" in desc:
        head = desc.split("Số nguyên", 1)[0].strip(" .")
        desc = head
    if spec.get("format") == "date-time":
        tag = "datetime"
    elif spec.get("format") == "date":
        tag = "date"
    elif spec.get("format") == "time":
        tag = "HH:MM"
    if spec.get("enum"):
        tag = "|".join(str(x) for x in spec["enum"])
    items = spec.get("items")
    if isinstance(items, dict) and items.get("type") == "object":
        fields = ",".join(k + ("*" if k in items.get("required", []) else "") for k in items.get("properties", {}))
        tag = f"list[{{{fields}}}]"
    elif isinstance(items, dict) and items.get("enum"):
        tag = "list[" + "|".join(items["enum"]) + "]"
    text = name
    if tag:
        text += f":{tag}"
    if desc:
        text += f" ({_ID_SOURCE.sub('từ ', desc)})"
    return text


def tool_line(tool: dict) -> str:
    params = tool.get("parameters") or {}
    required = set(params.get("required") or [])
    parts = []
    for name, spec in (params.get("properties") or {}).items():
        parts.append(_short_type(name + ("*" if name in required else ""), spec))
    line = f"{tool['name']}({', '.join(parts)}) - {tool.get('description', '')}"
    groups = params.get("x-one-of")
    if groups:
        line += " Bắt buộc một trong: " + " / ".join("+".join(g) for g in groups) + "."
    return line


def tool_names(item: dict, catalog: dict, drop_apps: frozenset = frozenset()) -> list:
    names = [t for a, app in item["context"]["installed_apps"].items() if a not in drop_apps for t in app["tools"]]
    names = [n for n in names if n in catalog and n != "sys.ask_missing_info"]
    return names + ["sys.ask_missing_info"]


def calendar_hint(now_iso: str) -> str:
    """Date arithmetic is the commonest slip of a small model, so the prompt spells out the next two weeks."""
    now = datetime.fromisoformat(now_iso)
    days = []
    for delta in range(0, 15):
        d = now + timedelta(days=delta)
        label = {0: " hôm nay", 1: " mai"}.get(delta, "")
        days.append(f"{_SHORT_DAYS[d.weekday()]} {d.day}/{d.month}{label}")
    return ", ".join(days)


def system_text(item: dict, catalog: dict, drop_apps: frozenset = frozenset()) -> str:
    ctx = item["context"]
    profile = ctx.get("user_profile", {})
    now = ctx["current_time"]
    lines = [SYSTEM, "", "Bối cảnh:", f"- Bây giờ: {now} ({_WEEKDAYS[datetime.fromisoformat(now).weekday()]})",
             f"- Các ngày tới: {calendar_hint(now)}",
             f"- Người dùng: {json.dumps(profile, ensure_ascii=False)}"]
    if ctx.get("location"):
        lines.append(f"- Vị trí: {json.dumps(ctx['location'], ensure_ascii=False)}")
    lines += ["", "Tool (* là bắt buộc):"] + [tool_line(catalog[n]) for n in tool_names(item, catalog, drop_apps)]
    return "\n".join(lines)


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def call_text(name: str, arguments: dict) -> str:
    return "<tool_call>\n" + dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


def result_text(result: dict) -> str:
    return "<tool_response>\n" + dumps(result) + "\n</tool_response>"


def turn(role: str, text: str) -> str:
    return f"<|im_start|>{role}\n{text}{END}"


def history_segments(item: dict, transcripts: dict) -> list:
    """(text, call) pieces of the history. ``call`` is set on the text of a tool call the assistant made, which has the
    same form as a generated turn, so the trainer can also learn from it."""
    out = []
    for t in item["history"]:
        if t["role"] == "user":
            out.append((turn("user", transcripts[t["audio"]]), None))
            continue
        calls, results = t.get("tool_calls") or [], t.get("tool_results") or []
        for i, call in enumerate(calls):
            out.append((GEN_PREFIX, None))
            out.append((call_text(call["name"], call.get("arguments") or {}) + "<|im_end|>", call))
            out.append(("\n", None))
            if i < len(results):
                out.append((turn("user", result_text(results[i])), None))
        out.append((GEN_PREFIX + (t.get("text", "") or DONE) + END, None))
    return out


def history_text(item: dict, transcripts: dict) -> str:
    return "".join(text for text, _ in history_segments(item, transcripts))


def prompt_text(item: dict, transcripts: dict, catalog: dict, drop_apps: frozenset = frozenset()) -> str:
    """Everything up to and including the latest request; the agent loop generates from here."""
    return (turn("system", system_text(item, catalog, drop_apps)) + history_text(item, transcripts)
            + turn("user", transcripts[item["audio"]]))


def step_text(name: str, arguments: dict, result: dict) -> str:
    """A finished call and its result, without the generation prefix."""
    return f"{GEN_PREFIX}{call_text(name, arguments)}{END}" + turn("user", result_text(result))


def gold_transcripts(item: dict) -> dict:
    turns = {t["audio"]: t["audio_text"] for t in item["history"] if t["role"] == "user"}
    return {**turns, item["audio"]: item["audio_text"]}


def apps_to_drop(item: dict) -> list:
    """Installed apps the gold calls never touch, largest first: removing them cannot change the right answer."""
    used = {c["name"].split(".")[0] for c in item["label"]["tool_calls"]}
    used |= {c["arguments"].get("tool_name", ".").split(".")[0] for c in item["label"]["tool_calls"] if c["name"] == "sys.ask_missing_info"}
    apps = item["context"]["installed_apps"]
    return sorted((a for a in apps if a not in used), key=lambda a: (-len(apps[a]["tools"]), a))


def final_call_policy(items: list):
    """A predicate for history calls worth learning from.

    History calls often pass filters that final-turn gold avoids, for example smart_home.get_status with a room. A call
    only teaches the right habit if its set of arguments is also common for that tool in final-turn gold.
    """
    seen = {}
    for item in items:
        for call in item["label"]["tool_calls"]:
            keys = tuple(sorted(call["arguments"]))
            seen.setdefault(call["name"], {})
            seen[call["name"]][keys] = seen[call["name"]].get(keys, 0) + 1

    def ok(call: dict) -> bool:
        counts = seen.get(call["name"])
        if not counts or sum(counts.values()) < 5:
            return True
        return counts.get(tuple(sorted(call.get("arguments") or {})), 0) / sum(counts.values()) >= 0.1

    return ok


def encode_conversation(item: dict, transcripts: dict, catalog: dict, tok, denoise: bool = False, max_len: int = 0,
                        drop_prob: float = 0.0, rng=None, history_ok=None) -> tuple:
    """(ids, labels) of a gold conversation, built segment by segment exactly as the agent loop feeds it.

    ``tok`` maps text to token ids. Labels fall on the assistant turns of the latest request, and on history tool calls
    that ``history_ok`` accepts. Unrelated apps leave the tool list with probability ``drop_prob``, which makes training
    steps cheaper, and then one at a time while the conversation is longer than ``max_len``, so long samples still train
    on a T4. An out-of-scope sample keeps its list: dropping apps there could only make the "no tool" answer easier.
    """
    removable = apps_to_drop(item) if item["label"]["tool_calls"] else []
    dropped = frozenset(a for a in removable if drop_prob and rng.random() < drop_prob)
    removable = [a for a in removable if a not in dropped]
    while True:
        ids, labels = _encode_once(item, transcripts, catalog, tok, denoise, dropped, history_ok)
        if not max_len or len(ids) <= max_len or not removable:
            return ids, labels
        dropped = dropped | {removable.pop(0)}


def _encode_once(item: dict, transcripts: dict, catalog: dict, tok, denoise: bool, dropped: frozenset, history_ok) -> tuple:
    ids, labels = [], []

    def add(text: str, train: bool = False) -> None:
        part = tok(text)
        ids.extend(part)
        labels.extend(part if train else [-100] * len(part))

    add(turn("system", system_text(item, catalog, dropped)))
    for text, call in history_segments(item, transcripts):
        add(text, call is not None and history_ok is not None and history_ok(call))
    add(turn("user", transcripts[item["audio"]]) + (THINK_OPEN if denoise else GEN_PREFIX))
    lead = (item["audio_text"] + THINK_CLOSE) if denoise else ""
    for call, result in zip(item["label"]["tool_calls"], item["label"]["tool_results"]):
        target = tok(lead + call_text(call["name"], call["arguments"]) + "<|im_end|>")
        lead = ""
        ids += target
        labels += target
        context = tok("\n" + turn("user", result_text(result)) + GEN_PREFIX)
        ids += context
        labels += [-100] * len(context)
    target = tok(lead + DONE + "<|im_end|>")
    ids += target
    labels += target
    return ids, labels
