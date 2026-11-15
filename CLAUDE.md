# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Zalo AI Challenge 2026, **LifeMate** track (`description.md`): a spoken Vietnamese request plus user context,
history and installed apps → an ordered list of tool calls on the organisers' simulated `zaic_tools.ToolEnv`.
Scored by `lifemate_score` (local copy: `src/lifemate/scorer.py`). Final delivery is an offline Docker image
(`docker/`, see `docker/README.md`) run on a hidden private test: ≤ 6B parameters in total, about 30 s per request,
no network, base models released before 26 Oct 2026, no labelling or training on public/private test data.

`solver/` and the root `predict.sh` belong to a different, rule-based track (DataMate, `solver/README.md`); they are not
part of LifeMate.

## Commands

```bash
conda env create -f environment.yml && conda activate lifemate   # CPU-only env, installs lifemate in editable mode
python -m pytest -q tests                                        # all tests (~1 min, CPU)
python -m pytest -q tests/test_view.py::test_agreement_leaves_the_main_text_unchanged   # one test
export LIFEMATE_DATA=$PWD/train+public_test/train+public_test    # needed for any local script that reads the data
```

The data package is nested one level deeper than `data.LOCAL_ROOT` expects, so set `LIFEMATE_DATA` (scripts that
hardcode `train+public_test/train/...`, such as `scripts/analyze.py`, fail without the right path).

This machine has **no GPU**: all training and inference runs on Kaggle kernels (2 × T4) driven by `scripts/kg.py`:

```bash
python scripts/kg.py [--account NAME] code -m "msg"          # upload src/lifemate as the private code dataset
python scripts/kg.py [--account NAME] push NAME jobs --hours 12 [--from-kernel OWNER/lifemate-X] [--dataset OWNER/D] \
    -- --plan "$(tr -d '\n' < scripts/plans/PLAN.json)" --deadline-hours 11.6
bash scripts/retry_push.sh ACCOUNT OWNER NAME "PUSH OPTIONS" scripts/plans/PLAN.json DEADLINE   # re-pushes while QUEUED
python scripts/kg.py [--account NAME] status|wait|collect NAME [--pattern '(\.json$|\.jsonl$|\.log$)']
python scripts/kg.py [--account NAME] quota
```

Accounts come from `~/.kaggle/kg_accounts.json`; each account has its own data/code datasets, so upload the code to
the account that will run it. `collect` writes to `outputs/NAME/` (gitignored, not synced between machines; collect
before analysing). Validation comparisons: `python scripts/compare_runs.py outputs/A/x_eval outputs/B/y_eval` (paired
bootstrap over the 386 validation samples, overall and by group).

Docker (the user is in the `docker` group but older shells are not): `sg docker -c "docker build -f docker/Dockerfile
-t lifemate:final ."` from the repo root with exported models in `./models` (`python -m lifemate.export_models ...`).

## Architecture

```
audio ─► PhoWhisper-medium + LoRA (asr.py) ─► transcript / readings view (view.py)
      ─► prompt (prompts.py) ─► Qwen3.5-4B text model + LoRA ─► agent loop (infer.run_agent) ─► ToolEnv calls
```

- **One prompt format for training and inference.** `prompts.py` renders system text, tool lines, history and the
  request; `train.py` (`encode_conversation`) and `infer.py`/`solve.py` must stay in sync through it. Changing the
  prompt means retraining.
- **Restating step (`--denoise`).** The first assistant turn opens a think block (`prompts.THINK_OPEN`) and restates
  what the user really said, then calls tools; later turns use an empty think block (`GEN_PREFIX`). Training targets
  the gold text. It is essential: the 69.72 run without it scored 62.00 on public. Keep `--denoise` in training,
  validation, public runs and the package.
- **Speech side.** `asr_train.py` fine-tunes LoRA on three folds to produce **out-of-fold** transcripts of train
  audio, so the LLM trains on realistic errors, and one all-data model for test. The current speech model is the
  mean of five LoRA copies (`asr.merge_adapters`, adapters joined by `+`). The **readings view** (`view.py`) shows the
  averaged reading of the latest request with the five single readings in braces where they disagree
  (`{thứ|tối} mai`); `--transcripts view:a.json,b.json,...` selects it. In the package, `solve.py --view-adapters`
  produces the readings at answer time (`asr.AdapterSwap` + `asr.lookup_decode` for speed).
- **LLM side.** `train.py` (LoRA on Qwen3.5-4B, time-capped schedule `schedule.py`) adds synthetic conversations for
  apps unseen in train (`synth_samples.jsonl`), name masking, and a side task (`--notes-aux notes_v2.jsonl`, notes
  written by Gemini, never by Claude). Several trained copies are averaged at inference (`--adapter a,b`, "soup").
  Plan 3 stream mode (`--extra`, `lifemate/stream.py`): one pass over new-data rows, each once, shuffled with replay,
  resumable across sessions (`state.pt`, `--resume auto:NAME`), from `--init-adapter`; `python -m lifemate.ddp train ...`
  (plan key `"0,1"`) trains one model on both T4s (gloo gradient sum). `infer.py` decodes greedily with prompt lookup (`--lookup 10`) and handles call parsing, repairs and budgets.
- **Kaggle job runner.** `jobs.py --plan '{"0": [[module, args...]], "1": [...]}'` runs one chain of `lifemate.*`
  modules per GPU; `{out}` expands to the output dir; `auto:NAME` finds a file/adapter from an attached kernel or
  dataset under `/kaggle/input`; `--deadline-hours` stops the kernel before Kaggle's limit. Plans live in
  `scripts/plans/`. Always give `infer` `--shard/--shards` in a plan (without it two workers start on one GPU).
- **Validation.** A fixed holdout `src/lifemate/splits.json`: 386 train samples (202 random + 184 from six apps held
  out of training). Fold-trained models are scored on it; all-data models can only be judged on the public
  leaderboard, which the user uploads by hand on challenge.zalo.ai (Claude prepares and checks the file).
  `--holdout-file fold:K` trains without fold K.
- `scripts/hearing_analysis/`, `scripts/notes/`, `scripts/first_error.py`: CPU analyses of saved runs. Their JSON row
  dumps are gitignored because they are derived from competition data.

## Record keeping

- `log.md` is the experiment log: every run gets a section (design, decision rule fixed before the run, kernel name,
  result, KEEP/DROP). Append; do not rewrite earlier entries except to point to later results.
  `ASR_IMPROVEMENT_PLAN.md` is the plan for the speech/view work. `log.md`, the plan files (`improve*_plan*.md`,
  `plan3_final.md`, `METHODOLOGY_REVIEW.md`), `eda.md`, `research_report.md` and `submissions.md` are kept on the
  local machine only (gitignored, removed from the repo on 16 Nov); `.cache/`, `output/` and `figures/` are
  derived and ignored too.
- The kaggle-grandmaster ledger in `.kaggle-gm/` records experiments and public scores
  (`PYTHONPATH=$KGKIT_HOME python -m kgkit ledger ...`); its `compare` needs scipy, which this env lacks.
- Competition data must not be published (the repo is private; Kaggle-style rules forbid sharing the data).

## Kaggle quirks

- Kernels run `pip install -U transformers peft accelerate` at start and have no flash-linear-attention, so Qwen3.5's
  linear-attention layers use the reference PyTorch path; keep the Docker image on that path too.
- A kernel slug may not equal an existing dataset slug (409). Pushes can sit QUEUED; `retry_push.sh` deletes and
  re-pushes as `NAME-r2`, `-r3`, ... A kernel Kaggle cancels cannot be attached to another one.
- `kg.py` forces IPv4 for the Kaggle CLI (`scripts/ipv4/sitecustomize.py`) because uploads hung on a dead IPv6 route.
