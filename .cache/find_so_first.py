import json, re

with open('data/public_test/questions.jsonl', 'r', encoding='utf-8') as f:
    questions = [json.loads(line) for line in f]

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = {json.loads(line)['id']: json.loads(line) for line in f}

matches = []
for item in questions:
    q = item['question']
    ql = q.lower()
    # Check if question starts with "so với" or "so " followed by a period and then another period:
    m = re.search(r'^(?:alo |ad oi )?so (?:sanh |vs |voi )', ql)
    if m:
        qid = item['id']
        matches.append((qid, item['business_id'], q, logs.get(qid, {}).get('handler'), logs.get(qid, {}).get('final')))

with open('.cache/so_voi_first.txt', 'w', encoding='utf-8') as out:
    for x in matches:
        out.write(f"ID: {x[0]} | BIZ: {x[1]} | HANDLER: {x[3]}\n")
        out.write(f"  Q: {x[2]}\n")
        out.write(f"  Ans: {x[4]}\n\n")

print(f"Total questions starting with 'so voi': {len(matches)}")
