# LifeMate submissions

| # | Date | File | Public score | Validation | Notes |
|---|---|---|---|---|---|
| 1 | 31 Oct 2026, 23:51 | `outputs/empty2` | 5.99 | | No tool calls. Tests the upload flow. |
| 2 | 1 Nov 2026, 15:21 | `outputs/exp9/public_dn/submission.jsonl` | 57.65 | 58.08 on 386 samples | First real score. Not a finished model. |
| 3 | 4 Nov 2026, 07:05 | `outputs/w1-d/public_full2/submission.jsonl` | 62.70 | 62.26 on 386 samples (`fold2`, same recipe) | All-data model `full2`, 2 epochs. Uploaded by the user. |
| 4 | 6 Nov 2026, 22:19 | `outputs/final1/public_avg5asr/submission.jsonl` | 66.68 | |  final1 LLM + five-copy speech. Upload first. |
| 5 | 6 Nov 2026, 22:18 | `outputs/final1/public_exp7asr/submission.jsonl` | 64.08 | |  Same LLM, exp7 single-copy speech (2 rows borrowed from the avg5 file). Reference. |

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

## Submission 3

Uploaded by the user on the portal on 4 Nov 2026 at 07:05 GMT+7 (portal file `329ffe3b-e2e2-46e8-8d69-1230fc72cece.jsonl`, label "SLM"). Public score **62.70**.

- **Language model:** Qwen3.5-4B with the `full2` LoRA adapter (`dangvudinh/lifemate-w1-llm`): all 1,545 train samples plus the same synthetic conversations (2,102 in total), 2.0 epochs, 1,051 steps, 9.5 h on a T4.
- **ASR and inference:** as submission 2: `exp7` transcripts from the all-data ASR model, `--denoise`, `--budget-s 60`, no agent rules. Run in `dangvudinh/lifemate-w1-d` (`outputs/w1-d/public_full2`), one shard.
- **Checks:** `profile_submission.py`: 634 of 634 lines, no duplicates, no tool outside the installed apps, state hash identical on replay. sha256 `5d6c998fdef65fd8b1bce49514c7c664142effdbf0a1df2407e4c98ca6997865`. 286 lines identical to submission 2.
- **Validation:** the all-data model cannot be validated. Its fold twin `fold2` (same recipe, validation held out) scored 62.26 against 58.08 for `fold_dn`, the fold model behind submission 2: +4.18, 95 % interval +0.37 to +8.03.
- **Reading:** public rose by 5.05 (57.65 to 62.70), in line with the validation gain. The public gain also includes training on the 386 validation samples, which submission 2's fold model did not see. Public and validation still agree within about half a point (62.70 against 62.26), as they did for submission 2 (57.65 against 58.08).
- Submission 4 (`public_full2_broaden`) was not made: broadening was dropped on validation after Session D, so it could not change a decision (`log.md`, "Session D result").
