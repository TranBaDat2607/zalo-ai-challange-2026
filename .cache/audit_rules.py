import json

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = [json.loads(line) for line in f]

with open('output/submission.jsonl', 'r', encoding='utf-8') as f:
    subs = {json.loads(line)['id']: json.loads(line) for line in f}

targets = {
    'trung thành': [],
    'sộp': [],
    'đổi ý': [],
    'ưa chuộng': [],
    'chăm chỉ': [],
    'đắt khách': [],
    'cao điểm': [],
    'nhà cung cấp chính': [],
    'ncc chính': [],
    'đợt': [],
    'topping': [],
    'bó': [],
}

for item in logs:
    q = item['question'].lower()
    for t in targets:
        if t in q:
            targets[t].append(item)

with open('.cache/special_rule_audit.txt', 'w', encoding='utf-8') as out:
    for t, items in targets.items():
        out.write(f"=== TARGET: {t} (Count: {len(items)}) ===\n")
        for item in items:
            out.write(f"ID: {item['id']} | BIZ: {item['business_id']} | HANDLER: {item['handler']}\n")
            out.write(f"  Q: {item['question']}\n")
            out.write(f"  Final: {item['final']}\n")
        out.write("\n")

print("Audit written to .cache/special_rule_audit.txt")
