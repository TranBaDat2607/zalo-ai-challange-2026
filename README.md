# LifeMate — a Vietnamese voice agent that turns requests into tool calls

Solution for the **LifeMate** track of the Zalo AI Challenge 2026
([task statement](description.md)). The input is a spoken Vietnamese request, the user's context and history, and the
apps installed on the device. The output is an ordered list of tool calls on the organisers' simulated `zaic_tools`
environment, or a call to `sys.ask_missing_info`, or an empty list. A sample scores 0 unless the final app state
matches the reference, and otherwise by how closely the calls match it.

The final solution is a single offline Docker image of **5.14 B parameters** (limit 6 B), about **9 s per request** on
a T4 (limit 30 s), with no network access and no external API. It scored **73.98 on the public leaderboard**.

## How it works

```
audio ─► PhoWhisper-medium + five LoRA adapters ─► transcript + readings view
      ─► prompt ─► Qwen3.5-4B + LoRA ─► restating step ─► agent loop on ToolEnv ─► submission.jsonl
```

- **Speech.** `vinai/PhoWhisper-medium` fine-tuned with LoRA (`asr.py`, `asr_train.py`). The shipped speech model is
  the mean of five adapters. For the latest request, the five single readings are also decoded and shown in braces
  where they disagree (`{thứ|tối} mai`), so the language model can choose between plausible hearings (`view.py`).
- **Agent.** `Qwen/Qwen3.5-4B` (text part only) fine-tuned with LoRA on the train conversations. Training uses
  out-of-fold speech transcripts, so the model learns from realistic recognition errors, not from clean text.
  Two copies are averaged ("soup").
- **Restating step.** The first assistant turn restates what the user really said, then calls tools. Without it the
  same model scored 62.00 on the public set instead of 69.72.
- **More training data.** Synthetic conversations for apps that train lacks, simulated mishearings, tool-choice and
  "ask for the missing value" exercises, and rewordings in northern, central and southern speech. Some were written by
  code and some by Gemini. The final model continues training for one pass over 7,805 such conversations.
- **Inference.** Greedy decoding with prompt lookup, fixed seeds, one `ToolEnv` per sample, a per-sample time budget
  (`solve.py`, `infer.py`). The prompt format is shared by training and inference (`prompts.py`).

## Results

| Model | Validation (fold 0) | Public |
|---|---|---|
| Without the restating step | — | 62.00 |
| Soup of two copies, five-copy speech with readings view (0019) | 71.57 (fold-0 twin 0012) | 69.72 |
| 0019 + 7,805 generated conversations, all-data copies (**final**) | — | **73.98** |

Notes:

- The validation split is fixed (`src/lifemate/splits.json`: 202 random samples plus 184 samples of six apps held out
  of training). Fold-trained models are scored on it; all-data models can only be judged on the public leaderboard.
- On the held-out fold the generated data lowered the score, while on the public set it raised it by about 4 points.
  We shipped it because the public set has apps that train lacks, and the generated data covers them.
- The private test score is not known yet.

Timing of the final package on all 634 public samples (Kaggle T4): mean 9.13 s, 95th percentile 14.27 s, maximum
20.18 s, no sample over 30 s, 0 errors.

## Run the final solution

```bash
docker load -i lifemate_final.tar.gz
docker run --rm --gpus all --network none \
  -v /path/to/private_test:/data -v "$PWD/result:/result" lifemate:final
```

The result is `result/submission.jsonl`, in the order of the split file, plus `timing.jsonl`. Details of the image,
the models and the data are in [`docker/README.md`](docker/README.md).

## Reproduce training

All training runs on Kaggle (2 × T4); the development machine has no GPU. `scripts/kg.py` pushes a kernel that runs
`python -m lifemate.jobs --plan <JSON>`, one chain of `lifemate.*` modules per GPU. The recipe for every shipped model
is written out step by step in [`docker/README.md`](docker/README.md#training-reproducing-the-models).

```bash
conda env create -f environment.yml && conda activate lifemate      # CPU-only dev environment
export LIFEMATE_DATA=$PWD/train+public_test/train+public_test       # the organisers' data package
python -m pytest -q tests                                           # unit tests (about 1 minute, CPU)

python scripts/kg.py code -m "msg"                                  # upload src/lifemate as a Kaggle dataset
python scripts/kg.py push NAME jobs --hours 12 -- --plan "$(tr -d '\n' < scripts/plans/PLAN.json)"
python scripts/kg.py status|wait|collect NAME
```

## Repository layout

| Path | What is in it |
|---|---|
| `src/lifemate/` | the package: speech (`asr*.py`), prompt and agent loop (`prompts.py`, `infer.py`, `solve.py`), training (`train.py`, `stream.py`, `ddp.py`), job runner (`jobs.py`), local scorer (`scorer.py`), export (`export_models.py`) |
| `scripts/` | Kaggle orchestration (`kg.py`, `plans/`), synthetic data generators (`make_synth*.py`, `p3/`), analyses |
| `docker/` | Dockerfile, `predict.sh` and the package README |
| `tests/` | unit tests |
| `solver/`, `predict.sh` | a different, rule-based track (DataMate); not part of LifeMate |

## Rules followed

- Only open-source base models released before 26 Oct 2026 (PhoWhisper-medium, Qwen3.5-4B).
- Trained on the organisers' train split and on synthetic data. `public_test` and `private_test` were never labelled
  or used for training or tuning; the only test-side inputs were the public tools catalog and public leaderboard scores.
- No network access and no external model or API at inference.
- The organisers' data package is not part of the repository (`train+public_test/` is gitignored) and must not be published.
