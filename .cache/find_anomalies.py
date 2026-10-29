import json

with open('output/submission.jsonl', 'r', encoding='utf-8') as f:
    subs = [json.loads(line) for line in f]

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = {json.loads(line)['id']: json.loads(line) for line in f}

anomalies = []

for item in subs:
    qid = item['id']
    t = item.get('type')
    ans = item.get('answer')
    log = logs.get(qid, {})
    q_text = log.get('question', '')
    bid = log.get('business_id', '')
    h = log.get('handler', '')

    # Check 1: None / empty
    if ans is None and t != 'unanswerable':
        anomalies.append((qid, bid, h, q_text, t, ans, 'Answer is None for non-unanswerable'))
    elif t == 'string' and (not ans or len(str(ans).strip()) == 0):
        anomalies.append((qid, bid, h, q_text, t, ans, 'Empty string'))
    elif t == 'number' and (ans is None or ans < 0):
        # Can number be negative? Usually only for profit / chenh lech
        if not any(k in q_text.lower() for k in ['chenh lech', 'tang hay giam', 'tang/giam', 'hon / kem', 'kem hon', 'loi nhuan', 'lai']):
            anomalies.append((qid, bid, h, q_text, t, ans, 'Negative number without difference keyword'))
    elif t == 'list' and (not ans or len(ans) == 0):
        anomalies.append((qid, bid, h, q_text, t, ans, 'Empty list'))
    elif t == 'table' and (not ans.get('rows') or len(ans.get('rows')) == 0):
        anomalies.append((qid, bid, h, q_text, t, ans, 'Empty table rows'))

with open('.cache/anomalies_basic.txt', 'w', encoding='utf-8') as out:
    for a in anomalies:
        out.write(f"ID: {a[0]} | BIZ: {a[1]} | HANDLER: {a[2]} | TYPE: {a[4]} | ANS: {a[5]}\n")
        out.write(f"  Reason: {a[6]}\n")
        out.write(f"  Q: {a[3]}\n\n")

print(f"Total basic anomalies: {len(anomalies)}")
