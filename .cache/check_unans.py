import json

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = [json.loads(line) for line in f]

unans = [x for x in logs if x.get('final', {}).get('type') == 'unanswerable']

with open('.cache/unanswerables.txt', 'w', encoding='utf-8') as out:
    for u in unans:
        out.write(f"ID: {u['id']} | BIZ: {u['business_id']} | HANDLER: {u['handler']} | REASON: {u['final'].get('reason')}\n")
        out.write(f"  Q: {u['question']}\n\n")

print(f"Total unanswerable: {len(unans)}")
