# LifeMate submissions

| # | Date | File | Public score | Validation | Notes |
|---|---|---|---|---|---|
| 1 | 31 Oct 2026, 23:51 | `outputs/empty2` | 5.99 | | No tool calls. Tests the upload flow. |
| 2 | 1 Nov 2026, 15:21 | `outputs/exp9/public_dn/submission.jsonl` | 57.65 | 58.08 on 386 samples | First real score. Not a finished model. |

Files under `outputs/` stay out of git.

## Submission 2

```
Audio → PhoWhisper-medium + LoRA → transcript → prompt → Qwen3.5-4B + LoRA → agent loop with ToolEnv → submission.jsonl
```

- **ASR:** PhoWhisper-medium with a fine-tuned LoRA (`exp7`). Public transcripts come from a model trained on all train samples.
- **Language model:** Qwen3.5-4B, text part only (4.21B parameters), with a LoRA adapter (`exp9`, run `fold_dn`), using the correction turn (`--denoise`).
- **Training data:** 1,159 real train samples, with the 386 validation samples held out, plus synthetic conversations for public-only apps: 1,716 conversations in total.
- **Training length:** stopped by its 3.6 h cap at step 349 of a planned 429 (0.81 epochs). The remaining steps were never trained.
- **Inference:** 618 samples from `exp9` and 16 from `exp9c`, with the same adapter and code, at `--budget-s 60`.
- **Checks:** `scripts/profile_submission.py` reports 634 of 634 lines, no duplicates, no calls to tools not installed, and no state hash differing on replay.

## Correction turn measurement (`exp10`, `exp10b`)

This compares `fold_dn` (step 349) with `fold` (no correction turn, step 300 by inference from the save interval), sample by sample on all 386 validation samples. No `fold` file was submitted.

| Measure | `fold_dn` | `fold` |
|---|---|---|
| Validation score | 58.08 | 55.16 |
| State hash correct | 67.62 % | 63.21 % |
| Mean seconds per sample | 9.28 | 7.25 |
| Maximum seconds | 31.06 | 17.64 |

- The difference is +2.91 points, with a paired bootstrap 95 % interval of -1.11 to +6.91, so it is inconclusive. `fold_dn` also had 49 more training steps.
- Timings cover the language model only, because ASR ran in a separate stage.
- **Decision:** the next training keeps `--denoise`. Consider removing it if one request in the retrained full pipeline, including ASR, exceeds the 30 s limit.
- To reproduce the comparison: `python scripts/compare_runs.py outputs/exp9/fold_dn_eval outputs/exp10_all/fold_eval`.
