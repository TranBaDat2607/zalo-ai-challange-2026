"""Chat messages for one sample. Inference and training share these so that the prompt cannot drift."""
import json

SYSTEM = (
    "Bạn là trợ lý giọng nói, thực hiện yêu cầu tiếng Việt của người dùng bằng cách gọi tool.\n"
    "- Gọi tool đọc để lấy ID và dữ liệu trước khi ghi; không tự đoán ID, giờ, số tiền.\n"
    "- Thiếu thông tin bắt buộc thì gọi sys.ask_missing_info với tool và các tham số còn thiếu.\n"
    "- Không app nào xử lý được, hoặc người dùng rút lại yêu cầu, thì không gọi tool nào.\n"
    "- Xong việc thì trả lời thật ngắn và không gọi thêm tool."
)
DONE = "Đã xử lý."


def tool_schemas(item: dict, catalog: dict) -> list:
    names = [t for app in item["context"]["installed_apps"].values() for t in app["tools"]]
    names = [n for n in names if n in catalog] + ["sys.ask_missing_info"]
    return [
        {"type": "function", "function": {
            "name": n, "description": catalog[n]["description"], "parameters": catalog[n]["parameters"]}}
        for n in names
    ]


def call_message(name: str, arguments: dict) -> dict:
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}]}


def result_message(result: dict) -> dict:
    return {"role": "tool", "content": json.dumps(result, ensure_ascii=False)}


def build_messages(item: dict, transcripts: dict) -> list:
    """``transcripts`` maps each audio path of the sample to its text."""
    context = {k: v for k, v in item["context"].items() if k != "installed_apps"}
    messages = [{"role": "system", "content": f"{SYSTEM}\n\nBối cảnh: {json.dumps(context, ensure_ascii=False)}"}]
    for turn in item["history"]:
        if turn["role"] == "user":
            messages.append({"role": "user", "content": transcripts[turn["audio"]]})
            continue
        for call, result in zip(turn.get("tool_calls", []), turn.get("tool_results", [])):
            messages += [call_message(call["name"], call["arguments"]), result_message(result)]
        messages.append({"role": "assistant", "content": turn.get("text", "")})
    messages.append({"role": "user", "content": transcripts[item["audio"]]})
    return messages


def gold_transcripts(item: dict) -> dict:
    turns = {t["audio"]: t["audio_text"] for t in item["history"] if t["role"] == "user"}
    return {**turns, item["audio"]: item["audio_text"]}


def gold_conversation(item: dict) -> list:
    """Training target: the gold calls one per turn, then a closing turn that teaches when to stop."""
    messages = build_messages(item, gold_transcripts(item))
    for call, result in zip(item["label"]["tool_calls"], item["label"]["tool_results"]):
        messages += [call_message(call["name"], call["arguments"]), result_message(result)]
    messages.append({"role": "assistant", "content": DONE})
    return messages
