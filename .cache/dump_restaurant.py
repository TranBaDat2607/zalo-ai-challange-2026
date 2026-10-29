import json

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = [json.loads(line) for line in f]

for bid in ['dev_007', 'dev_008']:
    b_logs = [x for x in logs if x['business_id'] == bid]
    with open(f'.cache/{bid}_audit.txt', 'w', encoding='utf-8') as out:
        for x in b_logs:
            qid = x['id']
            q = x['question']
            asof = x['as_of_date']
            ans = x['final']
            h = x['handler']
            out.write(f"ID: {qid} | AsOf: {asof} | Handler: {h}\n")
            out.write(f"  Q: {q}\n")
            out.write(f"  Ans: {ans}\n\n")

print("Dumped dev_007 and dev_008 audits")
