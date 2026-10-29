import json

keywords = [
    'trung thành', 'trung thanh',
    'sộp', 'sop',
    'đổi ý', 'doi y',
    'ưa chuộng', 'ua chuong',
    'chăm chỉ', 'cham chi',
    'đắt khách', 'dat khach',
    'cao điểm', 'cao diem',
    'nhà cung cấp chính', 'ncc chính', 'nha cung cap chinh', 'ncc chu luc', 'chủ lực',
    'máy cũ', 'may cu',
    'trả góp', 'tra gop',
    'khách quen', 'khach quen',
    'lượt xe', 'luot xe',
    'chiếc xe', 'chiec xe',
    'thợ', 'tho ',
    'sửa điện', 'sua dien',
    'nhớt', 'ruột', 'vá',
    'bảo hành', 'bao hanh',
    'topping',
    'thứ ', 'thu ',
    'đợt', 'dot'
]

sub = {}
with open('output/submission.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        item = json.loads(line)
        sub[item['id']] = item

logs = {}
with open('output/logs/answers_log.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        item = json.loads(line)
        logs[item['id']] = item

with open('data/public_test/questions.jsonl', 'r', encoding='utf-8') as f:
    questions = [json.loads(line) for line in f]

with open('.cache/keyword_matches.txt', 'w', encoding='utf-8') as out:
    for q in questions:
        text = q['question'].lower()
        matched = [k for k in keywords if k in text]
        if matched:
            qid = q['id']
            bid = q['business_id']
            quest = q['question']
            handler = logs.get(qid, {}).get('handler', 'unknown')
            ans = sub.get(qid, {})
            out.write(f"ID: {qid} | BIZ: {bid} | HANDLER: {handler}\n")
            out.write(f"  Q: {quest}\n")
            out.write(f"  Matched: {matched}\n")
            out.write(f"  Ans: {ans}\n\n")

print(f"Total questions matched written to .cache/keyword_matches.txt")
