import json, re

with open('output/submission.jsonl', 'r', encoding='utf-8') as f:
    subs = {json.loads(line)['id']: json.loads(line) for line in f}

with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    logs = [json.loads(line) for line in f]

type_mismatches = []

for item in logs:
    qid = item['id']
    q = item['question'].lower()
    bid = item['business_id']
    h = item['handler']
    sub = subs[qid]
    t = sub.get('type')

    # Check list indicators:
    # "top N", "N mat hang", "cac thang ... lan luot", "lan luot", "danh sach", "bang"
    wants_list = bool(re.search(r'\blan luot\b|\btop \d+\b|\b\d+ (?:mat hang|khach|dong may|sp)\b', q) and not re.search(r'\bbang\b', q))
    wants_table = bool(re.search(r'\bbang\b|cho (?:em |toi |mik )?(?:xin )?cai bang', q))
    wants_percent = bool(re.search(r'%\b|phan tram|ti le|pct\b|tang hay giam bao nhieu %|chiem bao nhieu %', q) and not re.search(r'may don|bao nhieu don|may nguoi|bao nhieu tien|doanh thu', q) and not wants_table and not wants_list)
    wants_date = bool(re.search(r'ngay nao|bua nao|ngay mo|thang nao|roi vao thang nao', q) and not re.search(r'bao nhieu ngay|may ngay|bao nhieu thang|may thang', q) and not wants_list and not wants_table)
    wants_string = bool(re.search(r'\bai\b|hang nao|mon nao|khach nao|tho nao|dong may nao|sp nao|mat hang nao|nhan vien nao|san pham nao|ten la gi', q) and not wants_list and not wants_table and not wants_date)

    if wants_table and t != 'table' and t != 'unanswerable':
        type_mismatches.append((qid, bid, h, q, t, 'wants table?'))
    elif wants_list and t != 'list' and t != 'unanswerable':
        # Could be top 1 or just "top 3"?
        if re.search(r'top [2-9]|\b[2-9] (?:mat hang|khach|dong may|sp)\b|\blan luot\b', q):
            type_mismatches.append((qid, bid, h, q, t, 'wants list?'))
    elif wants_percent and t not in ('percent', 'unanswerable') and re.search(r'bao nhieu %|may %|may phan tram|bao nhieu phan tram', q):
        type_mismatches.append((qid, bid, h, q, t, 'wants percent?'))
    elif wants_date and t not in ('date', 'unanswerable') and re.search(r'ngay nao|thang nao', q):
        type_mismatches.append((qid, bid, h, q, t, 'wants date?'))

with open('.cache/type_mismatches.txt', 'w', encoding='utf-8') as out:
    for m in type_mismatches:
        out.write(f"ID: {m[0]} | BIZ: {m[1]} | HANDLER: {m[2]} | GIVEN_TYPE: {m[4]} | FLAG: {m[5]}\n")
        out.write(f"  Q: {m[3]}\n\n")

print(f"Total potential type mismatches: {len(type_mismatches)}")
