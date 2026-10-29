import json, datetime as dt, sys
sys.path.insert(0, 'solver')
import periods as P
from textnorm import norm

with open('data/public_test/questions.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        item = json.loads(line)
        today = dt.date.fromisoformat(item['as_of_date'])
        for _, p in P.find_periods(norm(item['question']), today):
            if p.kind == 'month' and p.start <= today < p.end:
                print(f"{item['id']} ({item['business_id']}): asof={today}, p={p.start}..{p.end}: {item['question']}")
