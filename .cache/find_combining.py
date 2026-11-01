import json, re

with open('data/public_test/questions.jsonl', 'r', encoding='utf-8') as f:
    questions = [json.loads(line) for line in f]

with open('output/submission.jsonl', 'r', encoding='utf-8') as f:
    subs = {json.loads(line)['id']: json.loads(line) for line in f}

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = {json.loads(line)['id']: json.loads(line) for line in f}

patterns = [
    r'gop ca', r'ca \w+ lan \w+', r'gop het', r'tat ca cac', r'cong ca', r'tinh ca',
    r'ca hai', r'gop chung', r'cong het'
]

matches = []
for item in questions:
    q = item['question'].lower()
    for p in patterns:
        if re.search(p, q):
            qid = item['id']
            matches.append((qid, item['business_id'], item['question'], logs.get(qid, {}).get('handler'), subs.get(qid)))
            break

with open('.cache/combining_questions.txt', 'w', encoding='utf-8') as out:
    for m in matches:
        out.write(f"ID: {m[0]} | BIZ: {m[1]} | HANDLER: {m[3]}\n")
        out.write(f"  Q: {m[2]}\n")
        out.write(f"  Ans: {m[4]}\n\n")

print(f"Total matching combining phrases: {len(matches)}")
