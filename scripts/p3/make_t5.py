"""T5 of improvment_plan3.md: out of scope, made from real samples by uninstalling the app the request needs.

    python scripts/p3/make_t5.py     # outputs/p3/t5_full.jsonl, t5_fold0.jsonl

Source: a sample whose calls all use one app (contacts aside) and whose history does not use it. That app and the
apps that could stand in for it (GROUPS: sms / chat_ott / email, banking / ewallet / bill_payment, ...) leave the
installed apps, and the answer becomes no call at all, as train does for requests no installed app can serve (111 real
empty answers, e.g. "đặt dùm em chiếc xe ra sân bay" with no ride app). Contacts stays installed: looking a person up
is no use when nothing can call or message them. Requests with "nếu" are skipped. The request keeps its real
averaged reading.
"""
import copy
import json
import re
from collections import Counter

import common

GROUPS = [{"sms", "chat_ott", "email"}, {"banking", "ewallet", "bill_payment"}, {"ride_hailing", "bike_rental"},
          {"reminders", "tasks", "alarm"}, {"smart_home", "home_automation", "appliances"}, {"music", "podcast_radio"},
          {"phone", "video_meeting"}, {"gold_price", "exchange_rate"}, {"news"}, {"food_delivery", "shopping_list"}]


def group_of(app: str) -> set:
    return next((g for g in GROUPS if app in g), {app})


def history_apps(row: dict) -> set:
    return {c["name"].split(".")[0] for t in row["history"] if t["role"] == "assistant" for c in (t.get("tool_calls") or [])}


def build(rows: list, avg5: dict) -> tuple:
    out, apps = [], Counter()
    for r in rows:
        calls = r["label"]["tool_calls"]
        used = {c["name"].split(".")[0] for c in calls} - {"contacts"}
        if len(used) != 1 or "sys" in used:
            continue
        if re.search(r"(?<![\wÀ-ỹ])nếu(?![\wÀ-ỹ])", r["audio_text"].lower()):
            continue  # a condition another installed app might still act on
        gone = group_of(next(iter(used)))
        if gone & history_apps(r):
            continue
        item = copy.deepcopy(r)
        installed = item["context"]["installed_apps"]
        for app in gone:
            installed.pop(app, None)
        if not installed:
            continue
        item["label"] = {"tool_calls": [], "tool_results": [], "final_state": {}}
        texts = {a: avg5[a] for a in common.prompts.gold_transcripts(r)}
        out.append(common.conv("T5", r, texts, item=item, removed=sorted(gone & set(r["context"]["installed_apps"]))))
        apps[next(iter(used))] += 1
    return out, apps


def main() -> None:
    d = common.load()
    for name, rows in common.pools(d):
        out, apps = build(rows, d["avg5"])
        common.write(f"t5_{name}", out)
        print(json.dumps({"pool": name, "top_apps": apps.most_common(8)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
