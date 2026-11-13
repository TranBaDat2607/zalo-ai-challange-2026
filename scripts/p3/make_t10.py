"""T10: new requests written by Gemini for the 11 apps that only the public catalog has (no train sample uses them),
checked like T9. Research behind it (14 Nov): diversity of new situations, not copies, carries generalisation to unseen
tools (ToolACE, DIVE, arXiv 2601.17829); the fold-0 pilot lost points on apps the model had not seen.

    python scripts/p3/make_t10.py prepare --batches 40 [--per 4]   # phone states from make_synth's code, specs, examples
    env -u CLAUDECODE python scripts/p3/make_t10.py run --stage gen
    env -u CLAUDECODE python scripts/p3/make_t10.py run --stage judge
    python scripts/p3/make_t10.py collect                          # agreement + simulator replay + checks -> kept.jsonl
    python scripts/p3/make_t10.py build                            # outputs/p3/t10_full.jsonl (no fold-0 copy needed:
                                                                   # these apps are in no validation sample)

Sources (improvment_plan3.md rules): tool specs from the public catalog; app data built by scripts/make_synth.py's
state code (no public sample or *_environment/ is read); examples are real non-validation train requests that show the
read-before-write habit. Request text and calls come from Gemini only; this code selects and checks.
A batch: one public-only app (+ sometimes one common app: reminders, calendar, notes, or contacts + sms), its data, a
profile and time, three train examples. Kept when the blind judge gives the same calls, every call runs on the
organisers' simulator (zaic_tools Simulator), ids were read first, no app/tool named, times consistent with "now".
"""
import argparse
import copy
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import common
import make_t9 as t9
import review_rules
from make_t6 import asr_numbers

sys.path.insert(0, str(common.REPO / "scripts"))
import make_synth as ms  # noqa: E402
from zaic_tools.executor import Simulator  # noqa: E402  (make_synth put the public zaic_tools on the path)
from zaic_tools.validate import catalog_tools  # noqa: E402

OUT = common.OUT / "t10"
BATCHES = OUT / "batches"
ANS = {"gen": OUT / "gen", "judge": OUT / "judge"}
KEPT = OUT / "kept.jsonl"
STATES = {"grocery": ms.groc_state, "ecommerce": ms.ecom_state, "recipes": ms.rec_state, "pantry": ms.pan_state,
          "habit_tracker": ms.hab_state, "parking": ms.park_state, "public_transit": ms.tr_state,
          "train_bus_tickets": ms.trip_state, "event_tickets": ms.ev_state, "stocks": ms.st_state,
          "translator": lambda c: {}}
COMPANIONS = ["reminders", "calendar", "notes", "sms", None, None]


def catalogs() -> dict:
    pub = catalog_tools(json.loads((ms.PUBLIC / "public_test_tools_catalog.json").read_text(encoding="utf-8")))
    return {**pub, **common.load()["catalog"]}


def make_state(app: str, c) -> dict:
    out = STATES[app](c)
    return out[-1] if isinstance(out, tuple) else out


def companion_state(app: str, c) -> dict:
    if app == "sms":
        return {"sms": {"messages": []}, "contacts": {"contacts": ms.contact_rows(c)}}
    return {app: {"reminders": {"reminders": []}, "calendar": {"events": []}, "notes": {"notes": []}}[app]}


def examples(rows: list, hold: set, catalog: dict, rng: random.Random) -> list:
    """Real train requests (no history, no ask, outside validation) with a read call before a write call."""
    pool = []
    for r in rows:
        calls = r["label"]["tool_calls"]
        kinds = [catalog.get(c["name"], {}).get("kind") for c in calls]
        if r["id"] in hold or r["history"] or not calls or calls[-1]["name"] == t9.ASK:
            continue
        if "read" in kinds and "write" in kinds[kinds.index("read"):]:
            pool.append(r)
    return pool


def page(ctx: dict, states: dict, catalog: dict, exs: list) -> str:
    prof = ctx["user_profile"]
    lines = [f"Thời điểm hiện tại: {ctx['current_time']} (Asia/Ho_Chi_Minh). Người dùng: {prof['name']}, {prof['city']}; "
             f"nhà: {prof['home_address']}; nơi làm: {prof['work_address']}.", "", "Công cụ (* = bắt buộc):"]
    for a in states:
        lines += [t9.spec_line(catalog[t]) for t in sorted(catalog) if t.startswith(a + ".")]
    lines += ["", "Dữ liệu trong máy:"]
    lines += [f"{a}: {json.dumps(t9.trim(s), ensure_ascii=False)}" for a, s in states.items() if s]
    lines += ["", "Ví dụ thật (ở các ứng dụng khác, chỉ để thấy quy ước gọi):"]
    for e in exs:
        calls = [{"name": c["name"], "arguments": c.get("arguments") or {}} for c in e["label"]["tool_calls"]]
        lines.append(f"- Câu nói: {e['audio_text']}\n  Lời gọi: {json.dumps(calls, ensure_ascii=False)}")
    return "\n".join(lines)


def prepare(args) -> None:
    d = common.load()
    catalog = catalogs()
    rng = random.Random(args.seed)
    pool = examples(d["rows"], d["hold"], catalog, rng)
    BATCHES.mkdir(parents=True, exist_ok=True)
    for f in BATCHES.glob("b*.json"):
        f.unlink()
    apps = sorted(STATES)
    for n in range(args.batches):
        c = ms.Ctx(random.Random(f"{args.seed}:{n}"))
        app = apps[n % len(apps)]
        states = {app: make_state(app, c)}
        comp = c.rng.choice(COMPANIONS)
        if comp:
            states.update(companion_state(comp, c))
        extra = [a for a in ms.DISTRACTORS if a not in states and any(t.startswith(a + ".") for t in catalog)]
        installed = list(states) + c.rng.sample(extra, c.rng.randint(2, 6))
        ctx = {"current_time": c.iso(c.now), "timezone": "Asia/Ho_Chi_Minh", "location": {"lat": c.lat, "lng": c.lng},
               "user_profile": {"name": c.name, "home_address": c.home, "work_address": c.work, "city": c.city},
               "installed_apps": {a: {"tools": [t for t in catalog if t.startswith(a + ".")], "state": states.get(a, {})}
                                  for a in installed}}
        exs = rng.sample(pool, 3)
        (BATCHES / f"b{n:04d}.json").write_text(json.dumps(
            {"id": f"t10b{n:04d}", "file": f"b{n:04d}.json", "app": app, "apps": list(states), "context": ctx, "examples": [e["id"] for e in exs],
             "page": page(ctx, states, catalog, exs), "per": args.per}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"batches": args.batches, "requests": args.batches * args.per, "apps": apps}))


def prompt_for(stage: str, batch: dict) -> str:
    if stage == "gen":
        return t9.GEN.format(n=batch["per"], page=batch["page"])
    gen = json.loads((ANS["gen"] / batch["file"]).read_text(encoding="utf-8"))["reply"]
    reqs = "\n".join(f"- id: {batch['id']}_{k}\n  câu: {it.get('request', '')}" for k, it in enumerate(gen))
    return t9.JUDGE.format(page=batch["page"], requests=reqs)


def run(args) -> None:
    stage = args.stage
    todo = [b for b in sorted(BATCHES.glob("b*.json")) if not (ANS[stage] / b.name).exists()
            and (stage == "gen" or (ANS["gen"] / b.name).exists())]
    t9.run_batches(todo, ANS[stage], lambda batch: prompt_for(stage, batch), t9.SCHEMA[stage], args, stage)


class Env:
    """zaic_tools Simulator on the batch's state, with the ToolEnv-like .call make_t9.check expects."""

    def __init__(self, ctx: dict, catalog: dict):
        self.sim = Simulator({"id": "t10", "context": copy.deepcopy(ctx)}, {"tools": list(catalog.values())})

    def call(self, name: str, args: dict):
        return self.sim.call(name, args)


def collect(args) -> None:
    d = common.load()
    catalog = catalogs()
    twords = t9.tool_words(catalog)
    train_texts = {t9.norm(r["audio_text"]) for r in d["rows"]}
    reasons, kept, seen = Counter(), [], set()
    for g in sorted(ANS["gen"].glob("b*.json")):
        j = ANS["judge"] / g.name
        if not j.exists():
            continue
        batch = json.loads((BATCHES / g.name).read_text(encoding="utf-8"))
        gen = json.loads(g.read_text(encoding="utf-8"))["reply"]
        judge = {str(it.get("id")): it.get("calls") or [] for it in json.loads(j.read_text(encoding="utf-8"))["reply"]}
        row = {"id": batch["id"], "context": batch["context"]}
        for k, item in enumerate(gen):
            if not isinstance(item, dict):
                reasons["bad format"] += 1
                continue
            why = t9.check(item, judge.get(f"{batch['id']}_{k}", []), row, catalog,
                           lambda _sid: Env(batch["context"], catalog), twords)
            if not why and not any(c["name"].startswith(batch["app"] + ".") for c in item["calls"]):
                why = "no public-only app call"
            key = t9.norm(item.get("request", ""))
            if not why and (key in train_texts or key in seen):
                why = "duplicate"
            reasons[" ".join(why.split(" ")[:2]) if why else "kept"] += 1
            if why:
                continue
            seen.add(key)
            kept.append({"id": f"{batch['id']}_{k}", "batch": g.name, "app": batch["app"], "apps": batch["apps"],
                         "request": re.sub(r"\s+", " ", item["request"]).strip(),
                         "calls": [{"name": c["name"], "arguments": c.get("arguments") or {}} for c in item["calls"]],
                         "results": item["results"]})
    with open(KEPT, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"kept": len(kept), "reasons": dict(reasons.most_common()),
              "per_app": dict(Counter(r["app"] for r in kept).most_common()),
              "tools": dict(Counter(c["name"] for r in kept for c in r["calls"]).most_common())}
    (OUT / "collect_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def build(args) -> None:
    d = common.load()
    review_rules.set_marker_rates(d["rows"])
    noise = common.real_noise_from(d["rows"], d["avg5"])
    forms = common.spelling_forms(d["rows"], d["avg5"])
    kept = [json.loads(x) for x in KEPT.read_text(encoding="utf-8").splitlines() if x.strip()]
    out, why = [], Counter()
    for k in kept:
        batch = json.loads((BATCHES / k["batch"]).read_text(encoding="utf-8"))
        ctx = copy.deepcopy(batch["context"])
        ctx["installed_apps"] = {a: {"tools": v["tools"]} for a, v in ctx["installed_apps"].items()}
        req = t9.speech_form(k["request"], random.Random(f"form:{k['id']}"))
        item = {"id": k["id"], "audio": f"synth/{k['id']}.wav", "audio_text": common.match_spelling(req, [], k["calls"], forms),
                "context": ctx, "history": [], "label": {"tool_calls": k["calls"], "tool_results": k["results"]}}
        rates = review_rules.MARKER_RATES.get(ctx["user_profile"]["city"], {})
        if any(m in review_rules.words(item["audio_text"]) and rates.get(m, 0.0) < 0.05 for m in review_rules.REGIONAL):
            why["regional word the city rarely uses"] += 1
            continue
        if common.unsourced_places(item, {item["audio"]: item["audio_text"]}):
            why["unsourced place"] += 1
            continue
        rng = random.Random(f"{args.seed}:{k['id']}")
        text = noise.apply(asr_numbers(item["audio_text"], rng), rng, common.protected(item), common.QUESTION_MARK_SYNTH)
        out.append(common.conv("T10", {"id": k["id"]}, {item["audio"]: text}, item=item, apps=k["apps"]))
    common.write("t10_full", out)
    print(json.dumps({"kept_by_gemini": len(kept), "rows": len(out), "left_out": dict(why)}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--per", type=int, default=4)
    p.add_argument("--batches", type=int, default=40)
    r = sub.add_parser("run")
    r.add_argument("--stage", choices=["gen", "judge"], required=True)
    r.add_argument("--agy", default=str(Path.home() / ".local" / "bin" / "agy"))
    r.add_argument("--model", default=None)
    r.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("collect")
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, default=102)
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "collect": collect, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
