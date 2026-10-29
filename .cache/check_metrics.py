import json, re

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = [json.loads(line) for line in f]

with open('output/submission.jsonl', 'r', encoding='utf-8') as f:
    subs = {json.loads(line)['id']: json.loads(line) for line in f}

suspicious_metrics = []

for item in logs:
    if item['handler'] == 'h_metric':
        q = item['question'].lower()
        qid = item['id']
        bid = item['business_id']
        ans = subs[qid]
        
        # Check for keywords that normally indicate other handlers:
        flags = []
        if re.search(r'tang|giam|hon|kem|so voi|so thang|thay doi', q) and not re.search(r'tu \d+.*den \d+', q):
            flags.append('change/comparison')
        if re.search(r'chiem|ti le|phan tram|%', q):
            flags.append('share/percent')
        if re.search(r'cao nhat|nhieu nhat|it nhat|thap nhat|nhat\b|top \d+', q):
            flags.append('superlative/rank')
        if re.search(r'ai\b|khach nao|khach hang nao', q):
            flags.append('customer')
        if re.search(r'ngay nao|thang nao|thu may', q):
            flags.append('date/weekday')
        if re.search(r'no\b|cong no|chua tra|tra gop', q):
            flags.append('debt')
        if re.search(r'ton kho|con ton|con lai trong kho', q):
            flags.append('stock')
        if re.search(r'huy|tra hang|bi huy', q):
            flags.append('cancel')
        if re.search(r'gia cu|gia moi|tang gia|ha gia|doi gia', q):
            flags.append('price_change')
        
        if flags:
            suspicious_metrics.append((qid, bid, q, ans, flags))

with open('.cache/suspicious_metrics.txt', 'w', encoding='utf-8') as out:
    for m in suspicious_metrics:
        out.write(f"ID: {m[0]} | BIZ: {m[1]} | FLAGS: {m[4]}\n")
        out.write(f"  Q: {m[2]}\n")
        out.write(f"  Ans: {m[3]}\n\n")

print(f"Total suspicious h_metric: {len(suspicious_metrics)}")
