# LifeMate work log

The latest entry is at the bottom of each section.

## Rules I follow

- All training and inference run on Kaggle (GPU/CPU). This machine only edits code, downloads results and submits.
- Every submission file is downloaded here before it goes to the portal.
- Branches may be created freely, but they merge only into `dev`.
- From the competition rules: the agent never reads `<split>_environment/`, there is exactly one `Toocan
- every call made is in the submission, and nobody labels `public_test` to train or tune anything.

## Starting point (31 Oct 2026, 21:30)

- Portal: signed in, 0 LifeMate submissions. Leaderboard top: 98.95, 98.66, 98.20, then a pack at 96.5-96.7.
- Kaggle: 28.9 h GPU left until 7 Nov, two T4s per kernel. `lifemate-data` is already uploaded.
- Earlier work on the branch `quan-asr-eval`: QUAN-Transcribe reaches 27 % WER on this audio against 7 % on FLEURS, so
  the audio is hard and a general-purpose ASR number says little. The first training attempt ran out of memory at 7,000 tokens.

## What I learned from the data

- Public test has 11 apps that train does not have (stocks, parking, grocery, recipes, pantry, ...), so the agent must
  generalise beyond the training apps. Private test may add more.
- Read calls are scored too. A wasted read lowers precision, and a wrong write zeroes the sample through the state hash.
- Gold does not re-read what the history already shows. Example: gold price was read in an earlier turn, so the next
  conditional request goes straight to `reminders.create`.
- `sys.ask_missing_info` params are always sorted alphabetically in gold.
- `contacts.search.query` is not a fuzzy field, and gold almost always uses the contact's name exactly as it stands in the
  address book, so capitalisation and names from ASR matter.
- Audio averages 4.9 s per turn; one sample holds up to 69 s of audio across its history.
- Prompt size: the official tool template is too long for a T4, so I wrote a compact one. It is 2,570 tokens on average
  and 5,600 at most including gold steps.

## Experiments

### 31 Oct, evening: infrastructure

- Rewrote the agent loop: a hand-written ChatML prompt, one tool call per turn, KV cache reuse between steps, `env.validate`
  before every `env.call` so rejected calls never reach the call log, and a stop when the model repeats a call.
- Validation split (`src/lifemate/splits.json`): 202 random samples plus 184 samples that use six apps held out of training
  entirely (door_lock, learning, subscriptions, package_tracking, fitness, library). This imitates the unseen apps in public test.
- First training attempt ran out of memory because logits of long turns take gigabytes at a 248k vocabulary. The loss is now
  computed chunk by chunk on detached hidden states.
- The model silently used a slow Python fallback for its linear-attention layers. Added `flash-linear-attention`.
- `kernels push` while a run is active does not replace that run; the new version just never starts. The CLI has no stop
  command either, so every kernel now starts with a smoke test and carries a time limit.
- Kaggle allows at least two T4x2 sessions at once.

### 31 Oct, night: ASR benchmark on 500 train clips (no fine-tuning)

| Model | Params | WER % | Name recall % | Number recall % | Time for 500 clips |
|---|---|---|---|---|---|
| vinai/PhoWhisper-large | 1.54B | 25.3 | 66.8 | 70.2 | 170 s |
| Qwen/Qwen3-ASR-1.7B-hf | 2.04B | 26.2 | 60.9 | 71.9 | 55 s |
| vinai/PhoWhisper-medium | 0.76B | 27.7 | 64.4 | 59.6 | 100 s |
| openai/whisper-large-v3-turbo | 0.81B | 29.4 | 54.9 | 75.4 | 110 s |
| nvidia parakeet-ctc-0.6b (bf16 conversion) | 0.61B | 31.9 | 51.8 | 66.7 | 22 s |
| Qwen/Qwen3-ASR-0.6B-hf | 0.78B | 33.1 | 54.9 | 50.9 | 49 s |

- All models are far from their usual 7 % on clean audio. Errors are mostly phonetic ("bật" heard as "vật", "SJC" as "FTC").
- Models fail on different clips: picking the better of PhoWhisper-large and Qwen3-ASR-1.7B per clip would give 19.7 %.
- The LLM (text only) has 4.21B parameters, which leaves 1.79B for ASR under the 6B limit. Qwen3-ASR-1.7B therefore does not fit.

### Submissions

| # | Date | File | Public score | Notes |
|---|---|---|---|---|
| 1 | 31 Oct 23:51 | outputs/empty2 | 5.99 | No tool calls. Tests the upload flow; about 6 % of public samples are out of scope. |
| 2 | 1 Nov 15:21 | outputs/exp9/public_dn/submission.jsonl | 57.65 | First real score. PhoWhisper-medium plus Qwen3.5-4B LoRA on the validation fold (step 349 of 429, correction turn). Validation was 58.08. |

### 1 Nov, early morning: parameter budget, and speeding everything up

- Parameter limit: 6B in total, 5B for the LLM, and the rules do not say how parameters are counted. Qwen3.5-4B is a 4.66B
  checkpoint, of which the agent loads the 4.21B text part. PhoWhisper-large (1.54B) totals 5.75B with the text part but 6.20B
  with the full checkpoint. PhoWhisper-medium (0.76B) is under the limit either way, so it is the default ASR. Large has to earn
  its place with a clear gain, and would need a text-only LLM in the Docker image.
- ASR fine-tuning is the biggest win so far. PhoWhisper-medium with a LoRA on 3/4 of the train samples, measured on the other 1/4:
  27.7 % WER untuned, 12.76 % after one epoch, 11.0 % after two. Sentence styles repeat between folds, so this may be optimistic for new apps.
- Whisper always encodes 30 s of audio, but clips average 5 s. The encoder now takes only the clip length, which should make
  ASR training and inference several times faster.
- LLM training measured 11 s per conversation, too slow for one run to finish. Changes: system prompt cut from 608 to 283 tokens,
  shorter calendar and tool descriptions, unrelated apps randomly dropped from training prompts (mean 2,054 tokens, down from
  2,880), and history tool calls now count as training targets when their arguments match final-turn habits (80 % more target tokens).
- `exp3` was cancelled because it could not finish inside its time limit. `exp4` replaces it.
- The short Whisper input looked broken at first, with train WER 100.17 and no speed gain. A CPU comparison on Kaggle showed that the
  decoder was fine and that the same clips came out correctly. The real cause: with only 1 s of silence after the speech, some clips never decode an end
  token and repeat until the token limit, and those insertions blow up WER. Fixed with a 2 s tail and a per-clip token cap.
- `exp2` (old slow path) reached 10.77 % WER on PhoWhisper-medium at epoch 3 and was then cancelled, along with `exp4` (which would have
  trained on the broken transcripts). Thanks to the user's rule, cancelling through Chrome saved quota both times.

### 1 Nov, 02:10: runs in progress

- `exp5`, ASR stage on the fast code: three PhoWhisper-medium folds for honest out-of-fold transcripts, one all-data medium model
  that also transcribes public test, and one PhoWhisper-large fold for comparison.
- `exp6`, LLM stage: training on simulated ASR errors (confusions from the benchmark at half rate, 11.5 % WER), plus 564 synthetic
  conversations for the apps train lacks, with and without a first turn that restates the request.
- `exp5` also failed at first: without gradient checkpointing, long batches run out of memory, and a failed backward pass left its graph
  alive, so every later batch failed too. Both are fixed, and `exp7` replaces `exp5`. The fast path runs at about 1 s/step before checkpointing, against 5.3 s/step on the old path.
- New safety rules in the agent loop, from regularities in gold: `sys.ask_missing_info` is always the last call (217 of 217), so the agent stops
  right after it; an ID argument must already have appeared in earlier context (true for 1,277 of 1,278 gold calls); date-times always use `YYYY-MM-DDTHH:MM:SS+07:00`.
- Prepared but not yet tested: `src/lifemate/solve.py` (the offline solution) and `docker/`. The organisers' Docker guidelines are not out yet.

### 1 Nov, 03:45: ASR fine-tuning results (fold 0 of 3, tested on samples the model never saw)

| Model | LoRA epochs | Untuned WER (short input) | Fine-tuned WER | Time |
|---|---|---|---|---|
| PhoWhisper-medium | 5 | 38.9 % | **8.05 %** | about 60 min |
| PhoWhisper-large | 4 | 32.4 % | **7.38 %** | about 80 min |

Untuned on full 30 s input these were 27.7 % and 25.3 %, so fine-tuning cut the error rate by about 70 %. Medium was still improving when its learning rate ran out. Large gains only 0.67 points for twice the parameters.
- 04:30: the `exp6` variant with the correction turn was killed with SIGKILL at step 260 of 517, which points to the host running out of RAM rather than
  a GPU problem. Unproven suspect: `flash-linear-attention`. Early timings on untuned-model inference showed no real speed gain from it on a T4
  (5-8 s per sample either way). Next runs drop it to test this, log RAM, and save the adapter every 100 steps so a kill cannot lose everything.

### 1 Nov, 05:30: ASR stage finished (`exp7`)

Out-of-fold PhoWhisper-medium on all 5,036 train turns: **WER 8.87 %**, 47 % of turns exact, number recall 97.4 %, name recall 86.0 %, foreign-word recall 78.0 %.
On the same fold, PhoWhisper-large gives 8.08 % against 8.77 % for medium. That gain does not justify its size, so medium stays the ASR.
Public test transcripts come from a medium model trained on all train samples.
- 05:40: `exp6` is lost. Its surviving variant ran out of GPU memory on one long sample at minute 210, and that version only saved at the end, so about 5.5 GPU hours
  produced no adapter. Training now skips a sample that runs out of memory, caps conversations at 3,700 tokens, and saves every 100 steps.
- Without `flash-linear-attention` the first training step comes after 0.5 min instead of 5.6 min, and RAM is logged from now on.
- Later on 1 Nov: `flash-linear-attention` is gone. Training speed is the same without it (7.4 vs 6.9 s per conversation), and it took 5 minutes to warm up.
- RAM still grows over a run without it: `exp9` went from 9 GB to 15 GB per process, slowed to 9 steps in 42 minutes near the end, and one variant was killed.
  Those `rss_gb` values were peak RAM, and real baseline RSS is about 2 GB. The cause is still unknown. Training now trims memory every 20 steps and, above 9 GB, saves its full
  state and restarts itself in place (tested in the `smoke-resume` kernel, about 3 minutes per restart).

## Handoff (1 Nov 2026, 09:45)

The session stopped here at the user's request. **No real score exists yet**: the only submission is the empty baseline, 5.99.

### Still running on Kaggle

`exp9` keeps running without this session. It should finish by about 12:00 (its limit is 12:10).

| GPU | Variant | State |
|---|---|---|
| 1 | With correction turn (`--denoise`) | Training stopped at the time cap, step 349 of 429. Validation at 59 of 386 at 09:44, then public test inference. |
| 0 | Without correction turn | Killed for RAM at about step 350. No validation or public run. Its last saved adapter should be step 300, in `fold/adapter`; I have not seen the output yet. |

The partial validation mean is 76.3 on the first 59 samples only. These are mostly the easiest family and exclude the later samples, so do not read it as the final score.

### Done so far

- Agent loop with guards, compact prompt, trainer with OOM skip and restart, synthetic data for public-only apps (564 conversations, `scripts/make_synth.py`), noise model.
- ASR stage complete (`exp7`): out-of-fold transcripts `medium_train.json` at 8.87 % WER, all-data model, public transcripts `medium_public_test.json`.
- Decision: PhoWhisper-medium is the ASR. Large is only 0.7 points better on the same fold (8.08 % vs 8.77 %).
- Written but **not yet run**: `src/lifemate/solve.py`, `src/lifemate/export_models.py`, `docker/`. The agent guards (`tidy`, unseen IDs, stop after asking) first run in `exp9`.
- All code is on branch `lifemate-agent` (local only). **Not merged into `dev`, and nothing is pushed.**

### What to do next, in order

1. **Collect `exp9`** when it completes: `python scripts/kg.py collect exp9 --pattern '(\.json$|\.jsonl$|\.log$)'`
2. **Read the validation:** `python scripts/analyze.py outputs/exp9/fold_dn_eval --show 40`. It splits scores by family and by held-out apps, which shows how well the agent handles unseen apps.
3. **First real submission:** run `python scripts/profile_submission.py outputs/exp9/public_dn/submission.jsonl`, then upload that file in Chrome (Public Submissions, Submit new entry, hidden file input, description, Make submission). Scoring is instant. There are 5 submissions per day.
4. **Evaluate the variant without the correction turn**, from its step-300 adapter, to decide whether the correction turn helps. Check that `fold/adapter` exists first:
   `python scripts/kg.py push --hours 2.2 --from-kernel tranbadat/lifemate-exp7 --from-kernel tranbadat/lifemate-exp9 exp10 jobs -- --plan "$(cat scripts/plans/eval_no_correction.json | tr -d '\n')"`
   The comparison is not quite fair: step 300 has a higher learning rate than the other variant's step 349.
5. **Fix what the errors show** (prompt rules, more synthetic scenarios), judged on validation.
6. **Train on all samples** with the better variant: `scripts/plans/llm_full_template.json` (add `--denoise` to both steps if it wins), with `--from-kernel tranbadat/lifemate-exp7`. About 4.5 h plus 1.4 h inference, and the full-data score is the one that should climb the leaderboard.
7. **More ASR:** medium was still improving at epoch 5, so try 8 epochs. Also try a second fine-tuned reading next to medium (`--transcripts a.json,b.json` already merges them; medium plus turbo totals 5.78B with the text-only LLM).
8. **Final package, due 16 Nov 23:59 GMT+7:** export the models, run `solve.py` on Kaggle and check every sample stays under 30 s, and build the Docker image once the organisers publish their guidelines. Note `auto:full` would match both the LLM and ASR adapters, so pass explicit paths to `export_models`.
9. **Merge `lifemate-agent` into `dev`** at a good milestone. `dev` holds the DataMate solver, and only `dev` may receive merges.

### Quota and limits

- GPU: 17.8 of 30 h used at 09:44, reset on 7 Nov. `exp9` will use about 2.4 h more, leaving about 9.8 h this week, enough for steps 4 and 6 but not much else. Check with `kaggle quota`.
- A session costs quota per hour whether it uses one GPU or two, so always use both.
- Plans for repeat runs are in `scripts/plans/`. Push flags go before the kernel name.

## Update (1 Nov 2026, afternoon): `exp9` finished

This updates the handoff above.

### Results

- `exp9` stopped at its 6.3 h limit (Kaggle status: cancelled), at 618 of 634 public samples and before the merge step. Training took 216 min, validation about 60 min and the public run about 98 min, so the plan left almost no margin. Future plans need more time after training.
- Validation for the variant with the correction turn, step 349: **58.08** on 386 samples, hash correct on 67.6 %. The 76.3 at the handoff was only the first 59 samples.

| Group | Samples | Score | Perfect % |
|---|---|---|---|
| Bucket A | 55 | 74.62 | 69.09 |
| Bucket B | 133 | 68.92 | 60.15 |
| Bucket C | 198 | 46.20 | 38.38 |
| Held-out apps | 184 | 53.14 | 45.11 |
| Random | 202 | 62.57 | 54.95 |

- Errors seen so far: conditional requests take the wrong branch or the wrong account, ASR errors change the request, and reminder times are off.
- Timing: mean 9.3 s per sample, maximum 31.06 s, with `--budget-s 60`. The final solution needs the 25 s default or lower.

### Completing the submission

- `exp9c` ran the 16 missing samples from the saved `fold_dn` adapter in 4.9 min. Only `train.py` had changed since `exp9`, so inference is the same code. The new `--ids-file` form (an inline JSON list) is not committed yet.
- Merged in official order into `outputs/exp9/public_dn/submission.jsonl`. `profile_submission.py` reports 634 of 634 lines, no duplicates, no calls to tools not installed, and 0 of 634 state hashes differing on replay.
- **Submission 2, 1 Nov 15:21: public score 57.65**, against 58.08 on validation. The two are close, so the validation split looks like a fair guide to the public score. This is one comparison only.

### Changes to the next steps

- A kernel cancelled at its time limit keeps its outputs, but Kaggle refuses it as `--from-kernel`. **The `exp10` command in step 4 fails as written.** Upload `fold/adapter` as a private dataset first and attach it with `--dataset`, as with `tranbadat/lifemate-exp9-adapter` (which holds only `fold_dn`). The failed attempt at this was `exp9b`.
- GPU: 20.39 of 30 h used, 9.61 h left until 7 Nov.

## Methodology of submission 2 (public score 57.65)

This describes the method behind the score, as run in `exp7`, `exp9` and `exp9c`.

```
Audio → PhoWhisper-medium + LoRA → transcript → prompt → Qwen3.5-4B + LoRA → agent loop with ToolEnv → submission.jsonl
```

### 1. Speech to text (`exp7`)

- Model: PhoWhisper-medium (0.76B parameters) with a fine-tuned LoRA. Medium beat large on size: large gains only 0.7 WER points on the same fold for twice the parameters.
- Train transcripts are out-of-fold from three folds, at 8.87 % WER, so the LLM trains and validates on realistic errors. Public transcripts come from a separate medium model trained on all train samples.
- Whisper encodes only the clip length plus a 2 s tail, with a per-clip token cap.
- Transcripts are computed once and stored (`medium_train.json`, `medium_public_test.json`). The agent reads them instead of running ASR in the same process.

### 2. Language model training (`exp9`, `fold_dn`)

- Model: Qwen3.5-4B, text part only (4.21B parameters), with a LoRA adapter.
- Data: 1,159 train samples, with the 386 validation samples held out, plus synthetic conversations for public-only apps (`--synth package`): 1,716 conversations in total.
- Inputs: real out-of-fold ASR transcripts, `--noisy-only`.
- Generalisation: tools of unrelated apps are randomly dropped from prompts (`--tool-drop 0.5`), and history tool calls also count as targets when their arguments match final-turn habits (`--label-history`).
- Correction turn (`--denoise`): the model is trained to write the true request text first, then the tool calls.
- Length: planned 429 steps, but the 3.6 h cap stopped it at step 349 (0.81 epochs).

### 3. Inference: the agent loop (`src/lifemate/infer.py`)

- One `ToolEnv` per sample, and a compact hand-written prompt with user context, history and the installed apps' tools.
- Greedy decoding, one tool call per turn, with the KV cache reused between steps.
- Before each `env.call`: `tidy` cleans the arguments, `env.validate` checks the schema without logging a call, and any ID must already have appeared in earlier context. A rejected call goes back to the model as an error, with at most 2 retries per sample.
- The loop stops when the model makes no call, after `sys.ask_missing_info`, on a repeated call, after too many invalid calls, at 12 calls, or at the time or context limit.
- Settings for this run: `--budget-s 60`, which is above the 25 s default.

### 4. Building the submission

- `env.get_tool_calls()` and `env.get_state_hash()` give each line's `tool_calls` and `state_hash`, so the file follows the official template.
- 618 samples came from `exp9` and 16 from `exp9c`, using the same adapter and the same inference code, merged in official sample order.
- Checked with `scripts/profile_submission.py` before upload.

### 5. Evaluation

- Validation uses the fixed split in `src/lifemate/splits.json`: 202 random samples plus 184 samples from six apps held out of training, which imitates public test's unseen apps. It scored 58.08 against 57.65 on public.
- `public_test` was not labelled or used to train or tune anything.

### Limits of this method

- The adapter trained without the validation samples and did not finish its planned steps, so this is not the final model.
- Whether the correction turn helps is not yet measured.
- This is not the final offline form: ASR ran in a separate stage, inference ran across two kernels, and `solve.py` and `docker/` have not been run. One validation sample took 31.06 s, over the 30 s limit.

## Plan (1 Nov 2026): measure the correction turn cheaply (`exp10`)

Written before any run, so the results cannot shape the decision rule. This replaces step 4 of the handoff, which would have spent about 2.2 GPU hours.

### Question

Does the correction turn (`--denoise`) raise the score? The answer decides whether the all-data training uses it.

### What the existing data already shows (no GPU)

From `outputs/exp9/fold_dn_eval` on 386 validation samples:

- WER of the final request: 11.97 % from ASR, 11.58 % after the rewrite.
- The rewrite got closer to the true text on 101 samples and further on 48. On the other 237 the distance did not change.
- Of 322 samples with an ASR error, the rewrite was fully correct on 24.

So the correction turn barely corrects, and a large gain looks unlikely. WER weighs all words alike, so this does not settle the question.

### Design

- Run only the `fold` adapter (no correction turn, step 300 by inference from the save interval), and compare sample by sample with the `fold_dn` scores already in `outputs/exp9/fold_dn_eval`.
- Skip public test: it has no labels, so it cannot inform this comparison, and it was the largest cost (about 98 min).
- Split the samples across both GPUs. Use the same settings as `fold_dn`: `--budget-s 60` and the same transcripts.
- Stage 1: 199 samples, stratified by bucket and held-out group, with seed 2026 and never chosen by score (`scripts/plans/denoise_ids.json`). Stage 2, only if needed: the other 187.
- Upload `fold/adapter` as a private dataset, because Kaggle refuses `exp9` as a kernel source.
- `fold_dn` scores 59.35 on stage 1 and 58.08 overall, so stage 1 is slightly easier. Only paired differences are valid, never a comparison with 58.08.

### Decision rule

`d` = `fold_dn` score minus `fold` score on the same samples, with a paired bootstrap 95 % interval.

| Stage 1 result | Decision |
|---|---|
| `d <= 0` | Drop `--denoise` and stop. |
| `d >= 5` and the interval is entirely above 0 | Keep `--denoise` and stop. |
| Anything else | Run stage 2. On all 386, keep `--denoise` only if the interval is entirely above 0. |

### Known limits

- `fold` has 300 steps and `fold_dn` has 349, so the comparison favours `fold_dn`. That is why a tie goes to dropping `--denoise`.
- Looking at the results after stage 1 makes the true error rate slightly higher than the nominal 5 %.
- Expected 95 % half-width before the run: 3.8 to 6.1 points on stage 1 and 2.7 to 4.4 on all 386, assuming 15-40 % of samples change outcome with an RMS change of 0.7. Stage 1 will measure this share.
- Expected cost: about 0.35 GPU hours for stage 1, at most 0.7 h in total.

### Run record

- Stage 1 pushed as `exp10` on 1 Nov 2026, evening, with a 0.7 h limit, using plan `scripts/plans/denoise_stage1.json`. Stage 2 is ready in `scripts/plans/denoise_stage2.json`.
- `fold/adapter` is now the private dataset `tranbadat/lifemate-exp9-fold-adapter`. The file downloaded from Kaggle has a valid header with 400 tensors. No file records its step, so step 300 remains an inference.
- Paired analysis: `python scripts/compare_runs.py outputs/exp9/fold_dn_eval outputs/exp10/fold_eval`.

### Stage 1 result (`exp10`, 199 samples, 14.1 min on two GPUs, 0.23 GPU hours)

`a` is `fold_dn` (correction turn, step 349) and `b` is `fold` (no correction turn).

| Group | n | a | b | a - b | 95 % interval | a wins | b wins |
|---|---|---|---|---|---|---|---|
| All | 199 | 59.35 | 54.17 | +5.17 | -0.78 to +11.20 | 31 | 20 |
| Bucket A | 28 | 79.91 | 63.10 | +16.82 | +3.57 to +31.82 | 5 | 1 |
| Bucket B | 69 | 67.88 | 63.96 | +3.92 | -6.12 to +14.01 | 9 | 6 |
| Bucket C | 102 | 47.92 | 45.10 | +2.83 | -5.83 to +11.34 | 17 | 13 |
| Random | 104 | 64.75 | 54.46 | +10.30 | +2.60 to +18.31 | 17 | 7 |
| Held-out apps | 95 | 53.43 | 53.86 | -0.43 | -9.56 to +8.54 | 14 | 13 |

- 25.6 % of samples changed score, with an RMS change of 0.85, within the assumed range.
- Time per sample: mean 9.10 s against 7.13 s, maximum 26.18 s against 17.64 s, so dropping the correction turn saves about 2 s per sample.
- Rule outcome: `d >= 5`, but the interval includes 0, so stage 2 runs. No decision yet. Group rows are exploratory and were not part of the rule.

### Final result (`exp10` and `exp10b`, all 386 samples)

Merged per-sample files are in `outputs/exp10_all/fold_eval`. Stage 2 took 21.1 min. The whole measurement used 0.59 GPU hours, against about 2.2 h for the original plan. No public run and no submission were made for `fold`.

| Group | n | a (`fold_dn`) | b (`fold`) | a - b | 95 % interval | a wins | b wins |
|---|---|---|---|---|---|---|---|
| **All** | 386 | 58.08 | 55.16 | **+2.91** | **-1.11 to +6.91** | 57 | 41 |
| Stage 1 only | 199 | 59.35 | 54.17 | +5.17 | -0.78 to +11.20 | 31 | 20 |
| Stage 2 only | 187 | 56.72 | 56.22 | +0.51 | -4.75 to +5.81 | 26 | 21 |
| Bucket A | 55 | 74.62 | 70.04 | +4.58 | -4.61 to +14.25 | 6 | 4 |
| Bucket B | 133 | 68.92 | 67.65 | +1.26 | -4.91 to +7.51 | 18 | 14 |
| Bucket C | 198 | 46.20 | 42.64 | +3.56 | -2.56 to +9.57 | 33 | 23 |
| Random | 202 | 62.57 | 57.69 | +4.88 | -0.42 to +10.20 | 30 | 19 |
| Held-out apps | 184 | 53.14 | 52.38 | +0.76 | -5.25 to +6.69 | 27 | 22 |

| Other measure | `fold_dn` | `fold` |
|---|---|---|
| State hash correct | 67.62 % | 63.21 % |
| Stopped after asking | 54 | 21 |
| Stopped on a repeated call | 5 | 7 |
| Mean seconds per sample | 9.28 | 7.25 |
| 95th percentile seconds | 16.02 | 13.17 |
| Maximum seconds | 31.06 | 17.64 |
| Samples over 30 s | 1 | 0 |

- 25.4 % of samples changed score, with an RMS change of 0.80. A sign test on the 98 changed samples gives p = 0.13.
- **Decision under the rule written before the run: drop `--denoise` in the all-data training**, because the interval on all 386 samples includes 0.
- This is not proof that the correction turn has no effect. The data allow anything from a 1.1 point loss to a 6.9 point gain. `fold_dn` also had 49 more training steps, and this test cannot separate that from the correction turn.
- Dropping it has a measured benefit: about 2 s less per sample and a maximum well under the 30 s limit.
- Stage 1's +5.17 shrank to +0.51 on stage 2, so stopping at stage 1 would have been misleading.
- GPU: 20.99 of 30 h used, 9.01 h left until 7 Nov.

### Decision by the user: keep `--denoise`

This replaces the decision above, which followed the written rule. The measurements are unchanged, and the gain from the correction turn remains unproven.

- **The next training run keeps `--denoise`.** In `scripts/plans/llm_full_template.json`, add `--denoise` to both the training and inference steps.
- **Condition for review:** if the time to process one request in the retrained pipeline exceeds the competition's limit (30 s per sample), consider removing `--denoise`.
- The timings so far cover the language model only, because ASR ran in a separate stage. Check the limit on the full pipeline, including ASR, as run by `solve.py`.

## Merges (1 Nov 2026, evening)

- At the user's request, `lifemate-agent` was merged into a new local `dev`, based on `origin/dev`, and `dev` was merged into `main`. This request overrides the earlier rule that branches merge only into `dev`.
- Submission details are in `submissions.md`, which is committed. This file's latest edits are deliberately not committed, so `dev` and `main` hold its version from commit `c40bcb7`.
- The only conflict was `.gitignore`, resolved by keeping both sides. `description.md` on `dev` changed from the DataMate text to the LifeMate text already on `main`.
- Nothing is pushed.

## Phase 0 for Wave 1 (3 Nov 2026)

No GPU used. Code changes, all tested locally (41 tests pass; `tests/test_rules.py` is new):

- `train.py`: the cosine also reaches zero at the `--max-hours` deadline (`schedule.py`; `--no-time-decay` keeps the old schedule). `exp9` stopped at 81 % of its steps with the rate still at about a tenth of its peak. `--snapshot-epochs 1.0,1.5` also keeps `adapter_e1` and `adapter_e1.5`.
- `asr_train.py`: the same for its linear decay.
- `jobs.py`: `--deadline-hours` skips steps after the deadline and stops a running step with its whole process group, so the kernel ends as complete and stays attachable. A step stopped this way does not fail the kernel.
- `infer.py` and `solve.py`, both off by default:
  - `--broaden-search`: when a read with an optional name filter returns only empty lists, the agent repeats it without that filter, written into the conversation as its own call, at most twice per sample. Replaying the `exp9` `fold_dn` calls through ToolEnv, it fires on 23 reads in the 386 validation samples (library 12, contacts 8, smart_home 2, bike_rental 1). The wider lists hold 3 to 10 items, under 1.5 KB. A rule that shortened a required `query` never fired, so it was dropped.
  - `--ask-bias B`: subtracts B from the logit of `sys` where a tool name starts (`{"`, `name`, `":"`), so a close choice between asking and acting goes to acting. `ask_flips` counts the changes. Gold acts where `fold_dn` asked in 24 samples; the reverse happens in 7.
- `kg.py`: `--account NAME` reads `~/.kaggle/kg_accounts.json` (`main` = tranbadat, `acc2` = dangvudinh, whose token file stays outside the repo). New `upload SLUG PATH...`, `whoami` and `cli`. Pushes and dataset uploads now fail on the errors the CLI prints while exiting 0.

Uploads: a new version of `tranbadat/lifemate-code`, plus `dangvudinh/lifemate-code`, `dangvudinh/lifemate-asr-exp7` (the `exp7` `medium_train.json` and `medium_public_test.json`) and `dangvudinh/lifemate-data`.

GPU quota on 3 Nov: main 8.79 h left, acc2 30 h. Both reset on 7 Nov 00:00 UTC.

CPU test on acc2 (`dangvudinh/lifemate-smoke`, versions 1 and 2, no GPU used): the new code build, both datasets and the pip install (so internet) work, and the empty submission it writes matches the local one byte for byte.

### Wave 1 plan (written before any run)

| Session | Account | Plan | GPU0 | GPU1 | Limit (deadline) |
|---|---|---|---|---|---|
| A `w1-llm` | acc2 | `scripts/plans/w1_llm.json` | `fold2`: the `fold_dn` recipe for 2 epochs (8.3 h cap), then validation plain and with both rules | `full2`: the same on all train samples (9.6 h cap) | 11.8 h (11.4 h) |
| B `w1-asr` | main | `scripts/plans/w1_asr.json` | medium folds 0 and 1 at 10 epochs, then merge as `medium10` | fold 2, then the all-data model | 5.8 h (5.6 h) |
| C `w1-rules` | main | `scripts/plans/w1_rules.json` | `fold_dn` adapter with both rules | `fold_dn` adapter with broadening only | 1.6 h (1.4 h) |

Expected use: A about 10.5 h, B about 4.6 h (`exp7` took 58 min per 5-epoch fold), C about 1.1 h.

Comparisons, each a paired bootstrap on all 386 samples, as for `exp10`:

- C GPU1 against `outputs/exp9/fold_dn_eval`: broadening. Samples where it did not fire must come out identical; any other difference means inference has drifted.
- C GPU0 against C GPU1: ask bias 2.0.
- A `fold2_eval` against `fold_dn_eval`: longer training with the decay finished.
- A `fold2_eval_rules` against `fold2_eval`: both rules on the new adapter.

Decision rule: keep a change when its 95 % interval lies above 0. When the mean is positive but the interval includes 0, keep a rule only if the held-out-apps slice is not worse, because a rule costs almost nothing at run time. `full2` cannot be validated; submit it only if `fold2` beats `fold_dn`.

Launch commands (options before the kernel name: everything after the module goes to the module):

```
python scripts/kg.py --account acc2 push --hours 11.8 --dataset dangvudinh/lifemate-asr-exp7 w1-llm jobs -- --plan "$(tr -d '\n' < scripts/plans/w1_llm.json)" --deadline-hours 11.4
python scripts/kg.py --account main push --hours 5.8 w1-asr jobs -- --plan "$(tr -d '\n' < scripts/plans/w1_asr.json)" --deadline-hours 5.6
python scripts/kg.py --account main push --hours 1.6 --dataset tranbadat/lifemate-exp9-adapter --from-kernel tranbadat/lifemate-exp7 w1-rules jobs -- --plan "$(tr -d '\n' < scripts/plans/w1_rules.json)" --deadline-hours 1.4
```

## Plan for Waves 1–3 (3 Nov 2026, written before any run)

Phase 0 is done (see above). Wave 1 is the three sessions in the table above, not launched yet.

**Budget until 7 Nov 00:00 UTC:** acc2 30 h (A about 10.5, D about 2.8, Wave 2 about 9.5), main 8.79 h (B about 4.6, C about 1.1, about 3 spare). Both refill to 30 h on 7 and 14 Nov. At most 2 GPU sessions per account at once.

### Rules against overfitting

1. **Validation decides.** Use the fixed 386 samples and a paired bootstrap against the baseline on the same samples (`scripts/compare_runs.py`). Keep a change if its 95 % interval is above 0. A positive but unclear change stays only if it costs nothing at run time (an agent rule) and neither half (random samples, held-out apps) gets worse.
2. **Public LB only confirms.** Submit once per change that passed validation. Never tune a setting or pick between variants on it. There are 5 submissions per day.
3. **One recipe.** Fix epochs and flags on the fold model, then copy them unchanged to the all-data model.
4. **Confirm the agent rules on public once**, with the same model, rules on and off: they were designed from validation failures, so their validation gain is optimistic.
5. **Tiny grids.** The ask bias gets one value, two at most.
6. **Synthetic data from tool catalogs only**, never from public requests. Nobody labels or pseudo-labels public or private test.

### Session D (after A and B), acc2, about 2.8 h

- Inputs: `--from-kernel dangvudinh/lifemate-w1-llm`, `--dataset dangvudinh/lifemate-asr-exp7`, and B's `medium10` transcripts. Collect them from `tranbadat/lifemate-w1-asr` and upload them to acc2 with `kg.py --account acc2 upload lifemate-asr-m10 ...`.
- GPU0: `full2` on public exactly as submission 2 (old transcripts, no rules), then `fold2` on validation with the `medium10` transcripts.
- GPU1: `full2` on public with the `medium10` transcripts and the rules kept.
- Pick adapters with `--adapter auto:full2/adapter`. `auto:full2` also matches the snapshot folders, and the first match wins.
- Submission 3 is `full2` as before. Submission 4 adds the new transcripts and rules. Both are subject to the decisions below.

### Decisions after Wave 1

- **`full2`:** submit it only if `fold2_eval` clearly beats `fold_dn_eval` (58.08). Otherwise check the 1.0 and 1.5 snapshots on validation.
- **`medium10` transcripts:** use them if the out-of-fold WER drops by at least 0.5 points (from 8.87 %) and validation does not fall.
- **Each agent rule:** by rule 1, from Session C first, then `fold2_eval_rules`.

### Wave 2 (from 4 Nov, acc2, one session, about 9.5 h)

- **E1, tool-name masking:** training prompts sometimes replace app and tool names with random ones, so the model learns to read the tool descriptions. Judged mainly on the held-out-apps half.
- **E2, synthetic data for unseen apps:** generated from the train catalog only for the 6 held-out apps (`held_apps` in `splits.json`). It tests whether synthetic data helps apps the model has never seen, before more is made for the 11 public-only apps.
- Both are fold models: the Wave 1 recipe plus one change each, evaluated exactly like `fold2_eval` and compared with it.

### Wave 3 (7–16 Nov, fresh quota on both accounts)

- **Final model:** all data, everything kept, two seeds in one session, each merged into the base and the weights averaged. Keep a single-seed model as the fallback, because all-data models cannot be validated. Train on the `medium10` transcripts if they were kept.
- **End-to-end:** run `solve.py` (ASR and LLM in one process) on public on Kaggle. Every sample must stay under 30 s on a T4; the scoring A30 is about 2.5× faster. Total size under 6B, LLM under 5B.
- **Docker:** export with `export_models.py`, build from `docker/`, check it offline, upload by 15 Nov. The deadline is 16 Nov 23:59 GMT+7.
- **If quota is left:** a second ASR reading, or short reasoning distilled from a large model.

**Expected:** about 65–72 after Wave 1, about 70–80 after Waves 2–3. 90 needs ASR WER well below 7 % and a risky bet to pay off, so the final package should not depend on reaching it.

## Wave 1 run record (3 Nov 2026)

- Before launch: local source equals the staged code upload (`diff -r`), both `lifemate-code` datasets were versioned at 07:43-07:44 UTC with the same size, and the 41 tests pass with `LIFEMATE_DATA` set. Quota: main 8.79 h, acc2 30 h.
- 08:28 UTC (15:28 GMT+7): pushed A `dangvudinh/lifemate-w1-llm`, B `tranbadat/lifemate-w1-asr` and C `tranbadat/lifemate-w1-rules`, version 1 each, with the commands above unchanged.

### Wave 2 design (3 Nov 2026, written before any run)

Code, tested locally (44 tests pass, 3 new in `tests/test_mask.py`):

- **E1**, `train.py --mask-names 0.3`: in 30 % of training conversations, every installed app gets a made-up name of two or three syllables, and so does each of its tools (`door_lock.set_lock` becomes something like `kavo.timure`), the same throughout the conversation. The renaming is a text substitution before tokenizing, so it also covers descriptions that point to another tool ("từ door_lock.list_locks"), history calls and the `tool_name` of `sys.ask_missing_info`. `sys.ask_missing_info` keeps its name. Masking has its own random stream, so without the flag training is unchanged. 0.3 is the only value tried (rule 5).
- **E2**, `train.py --synth package,held`: 294 conversations for the six held-out apps (`src/lifemate/synth_held.jsonl`, made by `scripts/make_synth_held.py`, 42 scenarios × 7). They are written the way the public-only apps' data was: requests and app data from the train catalog and the state layouts in the train copy of `zaic_tools/apps/*.py`, every call run through that simulator. No sample using these apps was read. Habits come from non-validation train samples of other apps: read what an ID needs, then ask for what is still missing (gold does `contacts.search` before asking for an amount); pass a date when a day is named (weather, lottery, reminders do); `reminders.create(content, time)`, `alarm.create(time)`, `calendar.create_event(title, start)`.
- Dry run of the data path on the real data with the Qwen tokenizer: fold2's recipe gives 1,716 conversations (1,152 real), mean 1,793 tokens; E1 masks 507 of them, mean 1,804; E2 has 2,010, mean 1,714, and its real conversations encode byte-identically to fold2's.
- Found while checking habits: some non-validation train samples end in `sys.ask_missing_info` with a held-out tool as `tool_name` (for example `fitness.set_goal`), and 298 have a held-out app installed. The split keeps every sample that *calls* a held-out tool in validation, so the held-out half is slightly less unseen than it looks. It does not change any comparison, since every model shares the split.

Session (acc2, `scripts/plans/w2_e1e2.json`): GPU0 trains E1 and GPU1 trains E2, each with fold2's exact recipe plus its one change (8.3 h cap, snapshots at 1.0 and 1.5 epochs), then evaluates on the 386 validation samples with fold2_eval's flags (`--budget-s 60 --denoise`, no rules). Expected about 9.8 h; limit 11.0 h, deadline 10.6 h.

E2 sees 17 % more conversations in the same time, so it makes about 1.65 passes over the real data where fold2 makes about 1.88: the comparison holds compute fixed, not epochs.

Decision rule (rule 1): each of `e1_eval` and `e2_eval` against `fold2_eval`, paired bootstrap on all 386. Keep a change if the 95 % interval lies above 0. Each change targets unseen apps, so also report the held-out-apps half; a change that is positive overall with an interval including 0 is kept only if the held-out-apps half improves and the random half does not fall by more than 1 point. Keeping E2 means writing more catalog-only data for the 11 public-only apps in Wave 3, not adding `synth_held` to the final model, whose training already has real samples of those six apps.

Launch from 4 Nov 00:00 GMT+7 as planned, once the new code is uploaded to acc2:

```
python scripts/kg.py --account acc2 push --hours 11.0 --dataset dangvudinh/lifemate-asr-exp7 w2-e1e2 jobs -- --plan "$(tr -d '\n' < scripts/plans/w2_e1e2.json)" --deadline-hours 10.6
```

Code upload: `dangvudinh/lifemate-code` was versioned at 08:44 UTC with this code (build stamp "w2: E1 --mask-names, E2 --synth package,held"), 16 minutes after Session A was pushed, so A keeps the 07:43 build (its log prints the stamp). Checked at 12:30 UTC by downloading the dataset and diffing it against `src/lifemate`. `train.py`, `prompts.py`, `infer.py`, `synth_held.jsonl` and everything else Wave 2 and Session D run are equal. Only `solve.py`, `asr.py`, `export_models.py` and the CPU branch of `models.py` differ (Wave 3 packaging, below), and neither session uses them.

### Wave 3 preparation (3 Nov 2026, while Wave 1 runs; no GPU used)

- `solve.py`: warms ASR and LLM up before the first timed sample; a sample that raises still gets its line (the calls made so far and the state hash, or no calls), so one failure cannot cost every later line; writes `timing.jsonl` (seconds, steps, stop, rule counts, error per sample); `--shard/--shards` runs every n-th sample, one process per GPU, for the timing check on Kaggle.
- `asr.py` and `models.py`: CPU fallbacks for a smoke test of the offline package on a machine without GPU (Whisper in float32 on CPU; the LLM in bfloat16 with `LIFEMATE_CPU_DTYPE=bfloat16`). The GPU path is unchanged.
- `export_models.py --llm-adapter a,b`: merges the mean of several LoRA deltas (PEFT's exact `cat` combination). `tests/test_export.py` checks on a tiny model that every merged weight equals the mean of the two singly merged models.
- Local end-to-end run of `solve.py` with tiny random-weight models built from the real tokenizers (CPU, offline, 5 public samples in 2 shards): split found, one ToolEnv per sample, valid submission and timing lines.
- Packaging facts from `description.md`: test split mounted at `/data`, result at `result/submission.jsonl`, fully offline, 30 s per sample on one A30 (16 cores, 64 GB RAM), fixed seeds and greedy decoding, the package (training and inference code plus data) submitted on 16 Nov by 23:59 GMT+7 with a checksum and a public Google Drive link, at most 2 submissions.
- Blocker for the offline check: Docker is not installed on this machine and `sudo` needs a password. Asked the user to install it. Rootless Docker or Podman is no way around it: `newuidmap` is missing and `kernel.apparmor_restrict_unprivileged_userns = 1`. The machine has no GPU and 15 GB RAM, so the local check can only be a CPU run on a few samples (LLM in bfloat16).
- **Hard stop per sample (`solve.py` only):** the 27 s budget only stops *new* steps, and one step can decode 256 tokens (about 23 s on a T4 at 11 tokens/s, about 9 s on an A30). `Generator.stop_at` now ends a step that is still decoding at 28.5 s from the sample's start, after at least one token. A cut call usually fails to parse, so the agent stops with the calls made so far. `timing.jsonl` records `hard_stop`. Validation (`infer.py`) never sets it, so its decoding is unchanged. Test: `test_stop_at_cuts_a_running_step_after_one_token_and_none_leaves_it_alone` (46 tests pass), plus the tiny-model run of `solve.py`.
- **Docker layout changed to the `/data` → `/result` convention.** The rules say only "mount the split at `/data`, run the inference script, collect `result/submission.jsonl`", and the organisers' guideline has not been seen. The team's DataMate `predict.sh` reads `/data` and writes `/result/submission.jsonl`, which looks like the shared convention. The old image wrote `/app/result` from a fixed `ENTRYPOINT`, so `docker run ... bash predict.sh` would have broken it, and a `/result` mount would have collected nothing. Now everything lives under `/code`, the default command is `bash /code/predict.sh [DATA] [RESULT]` (defaults `/data`, `/result`; the final flags are set in the script), and the files are also copied to `/code/result/`. The image also carries the training code, `scripts/`, `tests/` and the transcripts (`/code/data`). A root `.dockerignore` keeps the audio and outputs out of the build context. Checked by running a path-substituted copy of `predict.sh` with the tiny models.
- `export_models.py` writes `sha256.json` (every exported file) before `parameters.json`, which stays the done marker. The models baked into the image can then be shown to be the ones the Kaggle end-to-end run checked. Ran `export_models.main` on tiny random models (two LLM adapters averaged plus a Whisper adapter): the checksums match `sha256sum`, and `solve.py` runs on the exported folders.
- Export on the real architecture, shrunk: a random Qwen3.5 built from the hub `config.json` (4 layers, 3 linear-attention and 1 full-attention, vision tower included, as on the hub) goes through `load_llm`, which gives the text-only `Qwen3_5ForCausalLM` (vision 0). Then LoRA with `train.py`'s `_TARGETS`, which hits all 10 module types: `q/k/v/o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`, `gate/up/down_proj`. Then `export_models` for one adapter and for two averaged, and a reload. The reloaded model is `Qwen3_5ForCausalLM` both times, and its logits match the model merged in memory (max difference 2e-7 single, 1.4e-6 soup; same argmax). Script: `qwen35_export_check.py` in the scratchpad.
- For the local CPU check of the image: `solve.py --budget-s/--hard-s` (defaults 27 and 28.5, the values `predict.sh` uses) and Whisper takes the LLM's CPU dtype (`LIFEMATE_CPU_DTYPE=bfloat16`: about 8.4 GB plus 1.5 GB instead of 20 GB). The GPU path is unchanged (float16). Checked with the tiny models in bfloat16.
- **Fix to the Docker requirements:** they pinned `flash-linear-attention==0.6.0`, but every Kaggle run so far logs that transformers falls back to its reference PyTorch code for the Qwen3.5 linear-attention layers (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`, `causal_conv1d_*`) because neither `flash-linear-attention` nor `causal_conv1d` is installed. All validation numbers and timings come from that path. With the package installed, the container would switch to Triton kernels that were never validated, and Triton compiles at run time, which needs a C compiler that `python:3.11-slim` lacks. Removed it. The Kaggle kernels install the newest `transformers`, `peft` and `accelerate` (`pip -U`) and print no versions. Before the image is built, the Wave 3 end-to-end kernel prints its versions (`solve.py` does), and `docker/requirements.txt` is pinned to them.

### Session C result (`tranbadat/lifemate-w1-rules`, complete 09:34 UTC, 66 min, both GPUs)

Same `fold_dn` adapter, transcripts and flags as `outputs/exp9/fold_dn_eval` (58.08). Outputs in `outputs/w1-rules/`.

| Comparison (a - b, 386 samples, paired bootstrap) | a | b | a - b | 95 % interval | random | held-out apps | fired on |
|---|---|---|---|---|---|---|---|
| broadening: `rules_broaden` - `fold_dn_eval` | 58.41 | 58.08 | +0.34 | -0.40 to +1.14 | +0.39 | +0.28 | 18 samples: 6 better, 4 worse |
| ask bias 2.0: `rules_both` - `rules_broaden` | 58.93 | 58.41 | +0.52 | -1.45 to +2.54 | -0.89 | +2.07 | 28 samples: 10 better, 7 worse |
| both rules: `rules_both` - `fold_dn_eval` | 58.93 | 58.08 | +0.86 | -1.25 to +2.95 | -0.50 | +2.34 | |

- **Inference has not drifted:** on the 368 samples where broadening did not fire, every prediction and score equals `fold_dn_eval`; likewise the 358 samples without an ask flip are identical between `rules_both` and `rules_broaden`.
- The ask bias halves the samples that stop after asking (56 to 28). Bucket A loses 3.64 (2 samples), bucket B gains 2.56.
- Mean time 8.6 s per sample (9.3 s in `exp9`), maximum 29.4 s, none over 30 s.
- **Decision on broadening: kept**, provisionally. The interval includes 0, but the mean is positive, it costs one read at most twice per sample, and neither half gets worse (rule 1).
- **Decision on the ask bias: dropped.** "Decisions after Wave 1" sends each agent rule to rule 1, which keeps an unclear change only if neither half gets worse; the random half falls by 0.89. (The Wave 1 table's looser wording, "held-out-apps slice not worse", would have kept it; rule 1 is the one named for this decision, and it is the stricter.) The held-out gain of +2.07 is noted: if the final model still over-asks on unseen apps, this is the first idea to revisit, with a new prespecified test rather than this result.
- Consequence for the plan: `fold2_eval_rules` (Session A) measures both rules together, which is no longer the configuration in use; it is reported but not used to decide. Session D's validation and its submission-4 run use broadening only, so that `fold2_eval_m10_broaden` - `fold2_eval_m10` confirms broadening on the new adapter.

### Session B result (`tranbadat/lifemate-w1-asr`, complete about 13:25 UTC, both GPUs)

Code build "w1: time-aware decay, snapshots, job deadline, broaden search, ask bias". Every step exited 0, none was stopped by the deadline. Outputs (transcripts, histories, adapter configs) in `outputs/w1-asr/`; the adapter weights stay in the kernel output.

| Fold (10 epochs, linear decay to zero) | Eval clips | WER at epoch 5 | WER at epoch 10 | Minutes |
|---|---|---|---|---|
| fold0 | 1,741 | 9.87 | 7.82 (`exp7` 5 epochs: 8.05) | 124 |
| fold1 | 1,633 | 11.99 | 10.33 | 124 |
| fold2 | 1,662 | 9.85 | 8.26 | 129 |
| all data (`full`, for public) | none | | | 169 |

Out-of-fold `medium10` against `exp7` `medium` on the same 5,036 turns (`asr_eval` normalised WER; paired bootstrap over samples, 2,000 rounds):

| Turns | `exp7` WER | `medium10` WER | Change | 95 % interval |
|---|---|---|---|---|
| all train | 8.87 | 8.71 | -0.16 | -0.37 to +0.05 |
| validation (386 samples) | 10.12 | 9.78 | -0.34 | -0.72 to +0.06 |
| random half | 10.00 | 9.35 | -0.64 | -1.25 to -0.04 |
| held-out-apps half | 10.26 | 10.24 | -0.02 | -0.59 to +0.53 |

Exact turns 47.0 to 48.4 %, name recall 86.0 to 87.2 %, number recall 97.4 to 97.9 %.

- **Decision: `medium10` is not used.** The rule written before the run needs the out-of-fold WER to drop by at least 0.5 points; it dropped by 0.16, inside noise. The `exp7` transcripts and the `exp7` all-data ASR model stay for training, validation and the final package. The gain is real on the random half only, too small to change the LLM's training data for, and its held-out half does not move.
- **Fix to Session D:** three of its four runs (`fold2_eval_m10`, `public_full2_m10_broaden`, `fold2_eval_m10_broaden`) only made sense if `medium10` passed, so `scripts/plans/w1_d.json` now holds what is still open. GPU0 runs `full2` on public as submission 2 was made (old transcripts, no rules), then half of `fold2_eval_broaden`. GPU1 runs `full2` on public with broadening, then the other half (`--shard 1 --shards 2`; `compare_runs.py` reads every `detail.*.jsonl`). `fold2_eval_broaden` minus `fold2_eval` confirms broadening on the new adapter. The `lifemate-asr-m10` upload is no longer needed. D shrinks to about 2.2 h (limit 3.0 h, deadline 2.7 h), with no `medium10` dataset attached.
- If `fold2_eval` does not clearly beat `fold_dn_eval`, Session D becomes `scripts/plans/w1_d_snapshots.json` instead: the 1.0- and 1.5-epoch snapshots of `fold2` on validation, one per GPU (Decisions after Wave 1).
- Quota after B: main 2.73 h left until 7 Nov.
- **Candidate for Wave 3 ("a second ASR reading"):** `medium10` is a second, independently trained reading, and its out-of-fold transcripts exist for all 5,036 train turns. The two readings differ on 49.7 % of train turns (53.7 % of validation turns, 53.9 % of public clips). Taking the better reading per turn would give 6.73 % WER (validation 7.82 %), against 8.87 and 8.71 % for either alone: an upper bound on what the LLM could recover. The code already handles it: `load_transcripts` and `solve.py --asr` take comma lists, and differing readings are shown joined by " | ". Two Whisper-medium models plus the LLM come to about 5.73B parameters (limit 6B), and ASR time doubles (about +0.5 s per sample on an A30). Testing it needs a `fold2`-recipe model trained and validated on both readings. It has a run-time cost, so by rule 1 it is kept only if the 95 % interval is above 0.

### Proposed, waiting for the user's approval (beyond the plan): early end-to-end dry run on main

- Main has 2.73 GPU h left until 7 Nov that the plan does not use. The riskiest untested step of Wave 3 is the end-to-end run: real Qwen3.5-4B and Whisper exported on Kaggle, then `solve.py` with ASR inside the 30 s budget, on T4s. Running it now with submission 2's models (`fold_dn` adapter from `tranbadat/lifemate-exp9-adapter`, `exp7` all-data ASR `asr_medium/full/best`) would surface any failure four days earlier. It also gives the per-sample timing with ASR included, and the agreement between the package path and the `infer.py` path, compared line by line with submission 2.
- Plan: `scripts/plans/w3_e2e_dry.json` (GPU0 exports, then solves shard 0 of 2; GPU1 waits for `parameters.json`, then solves shard 1). About 1.3 h. Command, not run:
  `python scripts/kg.py --account main push --hours 2.0 --dataset tranbadat/lifemate-exp9-adapter --from-kernel tranbadat/lifemate-exp7 w3-e2e-dry jobs -- --plan "$(tr -d '\n' < scripts/plans/w3_e2e_dry.json)" --deadline-hours 1.8`
- It needs the current code on main first (`kg.py --account main code`), since `tranbadat/lifemate-code` is the 07:43 build without the packaging changes.

### Wave 3 experiment session (draft, 3 Nov, written before any run; launch needs the user's go-ahead)

Two questions the final model depends on, answered on fold models before it is trained. One acc2 session from 7 Nov 00:00 UTC, `scripts/plans/w3_exp.json`, about 10.5 h (limit 11.5 h, deadline 11.1 h). It needs `--from-kernel dangvudinh/lifemate-w1-llm` (for `fold2/adapter`), `--dataset dangvudinh/lifemate-asr-exp7`, and `medium10_train.json` uploaded to acc2 (`kg.py --account acc2 upload lifemate-asr-m10 ...`).

- **GPU0, two readings (`fold2r`):** `fold2`'s recipe with `--transcripts auto:medium_train.json,auto:medium10_train.json`, validated with the same pair (`fold2r_eval`). Rule 1 against `fold2_eval`. It adds an ASR model at run time, so it is kept only if the 95 % interval is above 0.
- **GPU1, seed soup:** `fold2`'s recipe with `--seed 2027` (`fold2s2`). Then `soup_eval`, the mean of the `fold2` and `fold2s2` deltas (`infer.py --adapter a,b` now loads that mean, the same `merge_mean` as `export_models`; `tests/test_export.py`), and `fold2s2_eval` alone. The soup costs nothing at run time, so it follows rule 1 in full against `fold2_eval`: kept if the interval is above 0, or if the mean is positive and neither half is worse. Otherwise the final model is a single seed. `fold2s2_eval` minus `fold2_eval` shows how much two seeds of the same recipe differ, which sizes every other comparison.
- **Final model after it:** all data, the Wave 1 recipe, plus whatever Wave 2 and this session keep. Two seeds if the soup is kept, one seed if not.

### User decisions (3 Nov, about 14:10 UTC)

- **Early end-to-end dry run on main: approved.** Launched as written in the proposal above, after uploading the current code to `tranbadat/lifemate-code`.
- **Wave 3 experiment session (`scripts/plans/w3_exp.json`, two readings and seed soup, acc2 from 7 Nov 00:00 UTC): approved, both halves.** The final model is trained after it.
- 14:18 UTC: pushed `tranbadat/lifemate-w3-e2e-dry` version 1 with the command above (code build "w3 dry run: solve hard stop and budgets, export checksums, soup in infer, CPU dtype for ASR"; the staged upload equals `src/lifemate`, 47 tests pass). To check: it exports and runs without error, seconds per sample with ASR included on a T4, agreement with submission 2 (`outputs/exp9/public_dn` plus `outputs/exp9c/public_dn`, rebuilt by concatenation since the merged file is not on this machine).
- 14:20 UTC: uploaded `dangvudinh/lifemate-asr-m10` (`medium10_train.json`, `medium10_public_test.json`) for the Wave 3 experiment session. The acc2 code dataset stays on the 08:44 build until Wave 2 and Session D have started, so both run the build checked above. The new code (soup in `infer.py`) goes to acc2 before the Wave 3 session. Launch command for 7 Nov 00:00 UTC:
  `python scripts/kg.py --account acc2 push --hours 11.5 --dataset dangvudinh/lifemate-asr-exp7 --dataset dangvudinh/lifemate-asr-m10 --from-kernel dangvudinh/lifemate-w1-llm w3-exp jobs -- --plan "$(tr -d '\n' < scripts/plans/w3_exp.json)" --deadline-hours 11.1`

### Dry run result (`tranbadat/lifemate-w3-e2e-dry`, complete about 15:20 UTC, 1.0 h)

Outputs in `outputs/w3-e2e-dry/` (submission and timing per shard, merged into `public/` by the new `scripts/merge_e2e.py`, which refuses a run with missing or doubled samples; `models/parameters.json`, `models/sha256.json`, configs; the weights stay on Kaggle).

- **Export:** 3.3 min, exit 0. LLM 4,205,751,296 parameters (vision 0), ASR 763,857,920, total **4.97B** (limits: 6B, LLM 5B). Checksums written.
- **`solve.py` on all 634 public samples**, two T4s, one shard each, `--denoise`, 27 s budget and 28.5 s hard stop: every step exited 0, no sample raised. Seconds per sample with ASR included: mean **10.56**, p95 17.96, max **28.54**, none over 30 s. 4 were over 27 s: 3 stopped by the budget, 1 by the hard stop. On the A30 (about 2.5× a T4) that is about 4 s mean and 11 s max.
- **Against submission 2** (same models, through `infer.py` with batch transcripts and a 60 s budget): 614 of 634 lines identical (96.8 %), 625 with the same state hash, 32 empty answers in each. The differences are expected: per-sample ASR (different padding) and the shorter budget.
- `profile_submission.py`: 634 lines, no duplicates, nothing missing, no tool outside the installed apps, state hash identical on replay for all 634. It now honours `LIFEMATE_DATA`; it had the same hardcoded un-nested path as `analyze.py`.
- **Finding: Kaggle's image now has torch 2.11.0+cu130 (CUDA 13.0)**; transformers 5.22.1. **Decision: the Docker image keeps torch 2.11.0+cu128.** CUDA 13 needs NVIDIA driver 580 or newer, while CUDA 12.8 runs on 525 or newer, and the organisers' driver is unknown: a CUDA start-up failure would score 0. Same torch version; only the bundled CUDA libraries differ. To check exactly what the image runs, the final Wave 3 end-to-end kernel installs torch 2.11.0+cu128 and pins transformers, peft and accelerate to the Docker versions (`kg.py --no-pip --pip ...`). `solve.py` now also prints the peft, accelerate, numpy and soundfile versions.
- So the package path works on real models: export, offline loading, ASR inside the per-sample budget, one ToolEnv per sample, the 6B limit. What remains for Wave 3 is the final model and the Docker build.

### Docker and leaderboard access (3 Nov, about 16:00 UTC)

- The user installed Docker (29.1.3, Ubuntu `docker.io`) and joined the `docker` group. Checked: `hello-world` runs, and `docker build` works without buildx, through `sg docker -c "..."` until the next login. The blocker for the offline check is gone. The local check stays CPU-only (no GPU here).
- Leaderboard uploads: Chrome is not installed on this machine, so Claude in Chrome cannot connect. The user chose to upload by hand on https://challenge.zalo.ai/portal/lifemate. The procedure: collect the run from Kaggle, build and check `submission.jsonl` locally (`profile_submission.py`), give the user its path, and log the score they report in `submissions.md`.

## Wave 2 run record (4 Nov 2026)

- 17:00 UTC 3 Nov (00:00 GMT+7 4 Nov): pushed `dangvudinh/lifemate-w2-e1e2` version 1 with the logged command, unchanged. Code: the acc2 08:44 build checked above. acc2 quota before launch: 8.53 h used, 21.47 h left. Session A was still running, so acc2 has two sessions. Expected end about 03:30-04:00 UTC 4 Nov.

## Wave 1 results, continued (3-4 Nov 2026)

### Session A result (`dangvudinh/lifemate-w1-llm`, complete about 18:00 UTC 3 Nov, 9.5 h)

Code build "2026-11-03 14:44:12 (GMT+7) w1: time-aware decay, snapshots, job deadline, broaden search, ask bias", the 07:44 UTC build checked before launch. Every step exited 0. Outputs (metrics, predictions, adapter configs, log) in `outputs/w1-llm/`; the adapter weights stay in the kernel output.

- **Training:** `fold2` 858 steps, 2.0 epochs, 455 min; `full2` (all 1,545 train samples) 1,051 steps, 2.0 epochs, 568 min. No restarts, peak 13.0 GB on a T4, final loss about 0.06 for both. 1.0- and 1.5-epoch snapshots saved for both.

| Comparison (a - b, 386 samples, paired bootstrap) | a | b | a - b | 95 % interval | random | held-out apps |
|---|---|---|---|---|---|---|
| 2 epochs: `fold2_eval` - `fold_dn_eval` | 62.26 | 58.08 | **+4.18** | **+0.37 to +8.03** | +4.08 | +4.29 |
| both rules: `fold2_eval_rules` - `fold2_eval` (reported, not decisive) | 62.18 | 62.26 | -0.08 | -1.93 to +1.79 | -1.67 | +1.67 |

- `fold2_eval`: 58 samples better, 32 worse; bucket A +14.11 (+3.92 to +24.93), B +0.64, C +3.80. Stops after asking fall from 54 to 38. Mean 8.7 s per sample, max 21.2 s, none over 30 s.
- **Decision: 2 epochs kept, and `full2` goes to the public leaderboard** ("Decisions after Wave 1": `fold2_eval` clearly beats `fold_dn_eval`; the interval is above 0 and both halves gain about 4 points). Session D runs `scripts/plans/w1_d.json`, not the snapshot plan.
- `fold2_eval_rules` measures broadening plus the ask bias, which Session C already dropped. It repeats Session C's pattern (random half down, held-out half up), so it does not change that decision.

### Session D launch

- 18:01 UTC 3 Nov (01:01 GMT+7 4 Nov): pushed `dangvudinh/lifemate-w1-d` version 1 with the Session D command from "Session B result", unchanged (`scripts/plans/w1_d.json`). Code: the acc2 08:44 UTC build, which supports every flag the plan uses (checked in the downloaded copy: `--adapter auto:<run>/adapter` matching, `--ids-file splits`, `--broaden-search`, shards). acc2 quota before launch: 10.52 h used, 19.48 h left; Wave 2 is the other session. Expected end about 20:15-20:30 UTC.
- After it: submission 3 = `public_full2` (as submission 2 was made, new adapter), submission 4 = `public_full2_broaden` (rule 4: confirm the agent rule on public once, same model, rule on and off). `fold2_eval_broaden` - `fold2_eval` re-checks broadening on the new adapter.

### Wave 3 preparation: package with two readings (4 Nov, no GPU)

- In case the Wave 3 session keeps two ASR readings: `export_models.py --asr-adapter a,b` now merges each adapter into its own Whisper and saves them as `models/asr` and `models/asr2`, in the order given (the order the LLM was trained on). The parameter count adds both; the 6B check covers it (4.21B + 2 × 0.76B = 5.73B). One adapter exports exactly as before.
- `docker/predict.sh` passes `/code/models/asr`, plus `/code/models/asr2` when that folder exists, to `solve.py --asr`, which already takes a comma list. `scripts/plans/w3_e2e_template.json` has an `ASR_DIRS` placeholder instead of the fixed folder.
- Checked on the tiny random models: export with the same adapter twice gives both folders, 18 checksums all matching (6 in `asr2`), the ASR parameter count doubled; `solve.py` then ran 3 public samples with both readers loaded, without error. 47 tests pass.

### Session D result (`dangvudinh/lifemate-w1-d`, complete about 20:15 UTC 3 Nov, 2.0 h, both GPUs)

Code: the acc2 08:44 UTC build. All four steps exited 0. `auto:full2/adapter` and `auto:fold2/adapter` each matched exactly one folder (not the snapshots). Outputs in `outputs/w1-d/`.

- **Public runs** (`full2`, `--budget-s 60 --denoise`, as submission 2 was made): 634 samples each, mean 8.6 s, max 34.8 s (3 over 30 s at this 60 s budget; the package's 27 s budget and 28.5 s hard stop apply in Docker, not to a leaderboard file). `profile_submission.py` on both: 634 lines, nothing missing or doubled, no tool outside the installed apps, state hash identical on replay for all 634. Empty answers 5.4 %, asks 11.7 % (train gold 7.2 % and 14.0 %).
- `public_full2` against submission 2: 286 of 634 lines identical (45 %), 445 with the same state hash. `public_full2_broaden` against `public_full2`: broadening fired on 19 samples, 615 lines identical.
- **Broadening on the new adapter**, `fold2_eval_broaden` - `fold2_eval`: 62.33 against 62.26, **+0.08, 95 % interval -0.73 to +0.84**; random half -0.35 (1 better, 3 worse), held-out apps +0.55 (4 better, 1 worse). No drift between the two builds: the rule fired on 14 samples, exactly those 14 changed, and the other 372 have identical turns.
- **Decision: broadening is dropped.** Session C kept it provisionally, and this run was its confirmation on the adapter that ships. By rule 1 a change whose interval includes 0 stays only if neither half gets worse; the random half fell. Over both adapters it fired on 32 samples (11 better, 8 worse) and was designed from validation failures (rule 4), so its true effect on new data is likely near 0. The final flags are `--denoise` only: `docker/predict.sh` changed accordingly. The Wave 3 plans never used it.
- **Submission 3 = `outputs/w1-d/public_full2/submission.jsonl`** (sha256 `5d6c998f...6997865`), ready for the user to upload. **Submission 4 (`public_full2_broaden`) is not needed:** rule 4 confirms agent rules that are kept, and none is (the ask bias was dropped after Session C, broadening now). Submitting it could not change any decision (rule 2).
- **Submission 3 scored 62.70 on public** (uploaded by the user 4 Nov 07:05 GMT+7; submission 2: 57.65). It confirms the 2-epoch decision; public and validation agree within half a point again (62.70 against `fold2`'s 62.26). Details in `submissions.md`.

### Docker rehearsal with the dry-run models (4 Nov, no GPU): paused at the user's request

- Aim: build the real image and run it offline before the final models exist, so size, memory and time problems show up early. This machine has 15 GB of RAM (about 8 GB free), 4 GB of swap, an i5-12450H with AVX2 only and no GPU, so a CPU run of the 4.2B LLM in bfloat16 (about 10 GB with Whisper) is tight. Better to learn that now than at the final build.
- Prepared: `package_data/` holds the `exp7` transcripts (`medium_train.json`, `medium_public_test.json`); `models/` (empty for now) is where the exported models go; both are now in `.gitignore`.
- 00:15 UTC: started downloading the dry-run models (`kg.py --account main collect w3-e2e-dry --pattern ...`) and building the image's library layers (`docker build -f docker/Dockerfile -t lifemate:rehearsal .`). The first full install of the pinned requirements (torch 2.11.0+cu128 with its CUDA libraries, transformers 5.22.1, peft 0.21.2, accelerate 1.15.0) resolved and downloaded without error.
- About 00:25 UTC: **the user asked to stop the download and to download later.** Both jobs stopped; no process or container left. Left on disk: a partial `outputs/w3-e2e-dry/models/llm/model.safetensors` (317 MB of about 8.4 GB, with a `.kaggle-partial` marker). It is overwritten when the download resumes, and must not be used before `sha256.json` matches. Resume both only when the user says so.

## Wave 2 result (`dangvudinh/lifemate-w2-e1e2`, complete about 02:50 UTC 4 Nov, 8.7 h, both GPUs)

Code: the acc2 08:44 UTC build. All four steps exited 0: train E1 425.8 min, E2 465.4 min, evaluations 55.3 and 53.2 min. The background waiter died on a DNS failure (`api.kaggle.com` not resolved); `kg.py status` showed COMPLETE at 03:13 UTC. Collected logs and JSON only (`outputs/w2-e1e2/`); the adapters stay on Kaggle. acc2 quota after it: 20.19 h used, 9.81 h left until 7 Nov 00:00 UTC.

- Training: E1 858 steps, 1,716 conversations (as `fold2`); mean loss over the last half epoch 0.070 against `fold2`'s 0.056 (made-up names are harder to predict). E2 1,005 steps, 2,010 conversations, 0.049. No NaN, no error.

| Run | Score | − `fold2_eval` (62.26) | 95 % interval | Random (202) | Held-out apps (184) | Bucket A (55) | B (133) | C (198) |
|---|---|---|---|---|---|---|---|---|
| `e1_eval` (masking 0.3) | 62.94 | +0.68 | −2.94 to +4.38 | +0.30 | +1.11 | −11.48 (−20.89 to −3.03) | +1.04 | +3.82 |
| `e2_eval` (`synth_held`) | 62.34 | +0.09 | −3.55 to +3.70 | −1.58 | +1.91 | −15.40 (−25.45 to −5.90) | +4.01 | +1.75 |

- E1: 42 samples better, 41 worse; mean 8.5 s per sample, max 33.3 s (one sample hit `max_steps` after 12 steps; the package's 28.5 s hard stop would cut it), one unparsable output. E2: 38 better, 42 worse; mean 8.2 s, max 26.2 s. Empty answers: 26 and 25 (`fold2` 27).

**Decisions, by the Wave 2 rule written before the run:**

- **E1 (`--mask-names 0.3`) is kept.** Positive overall with an interval that includes 0, the held-out-apps half improves (+1.11) and the random half does not fall (+0.30). It costs nothing at run time. Its gain is not established, though: one training run each, and the next point shows that run-to-run noise is about as large.
- **E2 is dropped.** Positive overall (+0.09), but the random half fell 1.58 points, more than the 1 point allowed. Wave 3 writes no catalog-only data for the 11 public-only apps, so the `synth_samples.jsonl` trap for the Wave 3 experiment does not arise.

**Bucket A is noise, not a shared defect.** Both runs lose 11-15 points to `fold2` on bucket A, with intervals below 0, and gain on B and C. But E1 and E2 fail different samples: of `fold2`'s bucket A wins, 9 are against E1 and 10 against E2, only 3 in common. Their bucket A scores (77.25, 73.33) are where older runs were (`fold_dn` 74.62); `fold2`'s 88.73 was the lucky one. About 21 % of samples change between two training runs of nearly the same recipe, so a single-run paired bootstrap understates the uncertainty of a training change. The 2-epoch decision stands: three 2-epoch runs (62.26, 62.94, 62.34) against 58.08 for one epoch.

**Consequences for Wave 3:**

- The final recipe is `fold2`'s plus `--mask-names 0.3`. By rule 3 (one recipe), the Wave 3 experiments use that recipe and their baseline is `e1_eval`, not `fold2_eval`. The two questions are unchanged (soup of two seeds; two ASR readings), and so is the GPU time.
- 03:21 UTC: `dangvudinh/lifemate-code` versioned with the current code (build "w3: soup in infer, solve hard stop, export two readings"). Checked by downloading it and diffing against `src/lifemate`: identical apart from `BUILD.txt`. `train.py`, `prompts.py` and `data.py` are byte-identical to the 08:44 build that trained E1; `infer.py` differs only by the soup loading and `solve.py`'s per-sample cut, which validation never sets. 47 tests pass.

### Proposal (waiting for the user's approval): the soup half now, on acc2's leftover quota

acc2 has 9.81 GPU h that expire unused at the 7 Nov reset. The seed-soup half of the Wave 3 experiment fits in them and would answer three days early, leaving 7 Nov's quota for the final model. `scripts/plans/w3_soup.json`:

- GPU0: `e1s2`, E1's exact training command plus `--seed 2027` (the masking stream is seeded from `--seed`, so a different set of conversations gets different made-up names). Then `soup_eval`, the mean of the `e1` and `e1s2` deltas (`--adapter auto:e1/adapter,{out}/e1s2/adapter`; `auto:e1/adapter` matches only `e1/adapter`, not the snapshots).
- GPU1: waits for `e1s2/metrics.json` (training writes it after the final adapter), then `e1s2_eval`.
- Expected about 8.3 h (E1 trained in 7.1 h). Kernel limit 9.5 h, job deadline 9.2 h, both under the 9.81 h left.
- Rule (rule 1, written before the run): `soup_eval` against `e1_eval`. The soup costs nothing at run time, so it is kept if the interval is above 0, or if the mean is positive and neither half is worse; then the final model is two seeds averaged, otherwise one seed. `e1s2_eval` − `e1_eval` sizes the seed noise.
- Command, not run:
  `python scripts/kg.py --account acc2 push --hours 9.5 --dataset dangvudinh/lifemate-asr-exp7 --from-kernel dangvudinh/lifemate-w2-e1e2 w3-soup jobs -- --plan "$(tr -d '\n' < scripts/plans/w3_soup.json)" --deadline-hours 9.2`

### Soup session launch (`dangvudinh/lifemate-w3-soup`)

- About 03:28 UTC 4 Nov: **the user approved the proposal** (spend acc2's leftover hours on the soup half now).
- 03:31 UTC (10:31 GMT+7): pushed `dangvudinh/lifemate-w3-soup` version 1 with the command above, unchanged. Code: the 03:21 UTC acc2 build checked above. acc2 quota before launch: 20.19 h used, 9.81 h left. Expected end about 11:50 UTC (18:50 GMT+7). The background waiter now retries on network errors and stops only on a final kernel status.
- The 7 Nov session then holds only the two-readings half, on E1's recipe (`e1r`: `--mask-names 0.3` plus `--transcripts auto:medium_train.json,auto:medium10_train.json`, validated with the same pair, against `e1_eval`). `scripts/plans/w3_exp.json` is rewritten once the soup result is in, since its free GPU depends on it.
- 03:34 UTC: `tranbadat/lifemate-code` versioned with the same code (same build message). Checked by download and diff against `src/lifemate`: identical apart from `BUILD.txt`. Both accounts now run the same code. Kaggle shows no log while a kernel runs (`kernels output` returns nothing), so the waiter is the only check until the end.

## Status for the user's review (4 Nov 2026, 10:55 GMT+7)

At the user's request ("stop everything you are doing ... write in the log.md what you have done, what you are doing and plan for future, i will review it"), all local work stopped at 10:54 GMT+7 (03:54 UTC). The background waiter is stopped, nothing is downloading or building, and no container is running. Nothing new will be launched until the user has reviewed this section.

### 1. What has been done

| # | Uploaded (GMT+7) | Public score | Validation (386 samples) | What it was |
|---|---|---|---|---|
| 1 | 31 Oct 23:51 | 5.99 | | Empty file, to test the upload |
| 2 | 1 Nov 15:21 | 57.65 | 58.08 | First real model; its training stopped early, at 0.81 epochs |
| 3 | 4 Nov 07:05 | **62.70** | 62.26 | Wave 1 model: trained for 2 full epochs, on all training data |

Validation and public have agreed within half a point both times, so the validation set is a trustworthy guide.

- **Phase 0 (3 Nov, no GPU):** training-schedule fixes (the learning rate reaches zero by the time cap; snapshots at 1.0 and 1.5 epochs), a deadline guard for Kaggle jobs, two optional agent rules (search broadening, ask bias), and the second Kaggle account (acc2).
- **Wave 1 (3 Nov, both accounts):**
  - Training for 2 full epochs: +4.18 on validation (95 % interval +0.37 to +8.03), so **kept**. It produced submission 3, +5.05 on public.
  - Speech model retrained for 10 epochs (`medium10`): error rate 8.87 % to 8.71 %, under the 0.5-point bar, so **not used**.
  - Ask-bias rule **dropped** (random half worse). Search broadening was kept provisionally, then **dropped** after the re-check on the new model (+0.08).
  - Early end-to-end test of the package path on Kaggle (export, speech and agent in one program, all 634 public samples, submission 2's models): passed. Mean 10.6 s and max 28.5 s per sample on a T4, against a 30 s limit (the organisers' A30 is about 2.5× faster). 4.97B parameters, limit 6B.
- **Wave 2 (3-4 Nov, acc2):**
  - E1, made-up tool names in 30 % of training conversations: 62.94 against 62.26 (+0.68, interval -2.94 to +4.38). **Kept** by the rule written before the run (both halves up, nothing added at run time), but the gain is not proven.
  - E2, synthetic data for unseen apps: +0.09, random half -1.58, so **dropped**.
  - Finding: two training runs of nearly the same recipe disagree on about 1 sample in 5. On 386 samples, gains below about 3.7 points cannot be told apart from luck.
- **Docker preparation (no GPU):**
  - Package layout: test data in at `/data`, result out at `/result`, fully offline.
  - Model export with checksums, a hard 28.5 s stop per sample, and room for one or two speech models.
  - Library versions pinned, with torch 2.11.0 built for CUDA 12.8 so that older GPU drivers still work. The user installed Docker.
  - A local rehearsal build was started and **stopped at the user's request** (4 Nov, about 07:25 GMT+7). A partial 317 MB model file remains in `outputs/w3-e2e-dry/models/llm/` and must not be used.
- **4 Nov:** current code uploaded to both Kaggle accounts and checked file by file (10:21 and 10:34 GMT+7).

### 2. What is running now

- **One Kaggle session, `dangvudinh/lifemate-w3-soup`**, launched 10:31 GMT+7 with the user's approval.
  - It trains a second copy of the E1 model with another random seed. It then scores the average of the two copies, and the new copy alone, on the 386 validation samples. It makes no leaderboard file.
  - It runs on acc2's leftover hours, which expire unused at the 7 Nov reset. Limit 9.5 h; expected end about 18:50 GMT+7.
- **It cannot be paused from here.** Kaggle's command-line tool has no stop command, only "delete", which removes the notebook and its results and needs the user's approval. To stop it, use the Stop button on https://www.kaggle.com/code/dangvudinh/lifemate-w3-soup (acc2 account), or ask Claude to delete it. Left alone, it ends by itself, and its results (a few MB) are collected only when the user says so.
- GPU hours: acc2 about 0.3 h left after this session, main 1.72 h. Both reset to 30 h at 07:00 GMT+7 on 7 Nov, and again on 14 Nov.

### 3. Assessment

- The one large gain was Wave 1 (+5 on public). Since then each idea has been worth 0 to about 1 point, cost about a day of waiting, and was too small for the validation set to measure.
- The plan's forecast (65-72 after Wave 1, 70-80 after Waves 2-3) was too optimistic. A realistic final score is about **63-65**.
- Where the remaining points go (error analysis of 3 Nov, on the older 58.08 model):
  - speech recognition mistakes: about 14 points
  - wrong argument values: about 12
  - wrong, missing or extra tools: about 11
  - asking when it should act: about 6

  The recipe tweaks of Waves 2-3 address none of these. Speech recognition has already been pushed: a model twice the size cut the error rate by only 0.7 points, and longer training by 0.16.

### 4. Proposed plan (for review; nothing launched)

**Option A (recommended): stop the small experiments and secure the final package.**

| When (GMT+7) | Step | Needs |
|---|---|---|
| 4 Nov evening | If the soup session is left to finish: collect its small result files and apply the written rule. The final model is then two averaged copies, or one | user's OK to collect |
| 7 Nov 07:00 | Train the final model on all training data with the E1 recipe (one or two copies), about 10 h. The two-speech-readings test is skipped | in the approved plan |
| 7 Nov, about 17:00-20:00 | Run the complete package (speech, then agent) on the 634 public samples on Kaggle, with the exact Docker library versions, about 1.5 h. This also checks the 30 s limit | in the approved plan |
| 7 Nov, about 20:00 | Check `submission.jsonl` (`profile_submission.py`) and give it to the user for the leaderboard as submission 4. Expected about 63-64, ±3 by chance | user uploads |
| 8-10 Nov | Download the final models (about 10-11 GB), build the Docker image (about 4 GB of libraries), and run it offline here on a few samples (CPU, slow) | user's go-ahead for the download |
| by 14 Nov | Image file (estimated 12-15 GB compressed) and its SHA-256 checksum ready. The user uploads it to Google Drive with a public link and fills in the "Solution Submission" form. Only the last of up to 2 submissions is evaluated. A free Google Drive holds 15 GB in total, so check the space early | user |
| 16 Nov 23:59 | Hard deadline for the package | |
| 20 Nov 09:00 to 23 Nov 23:59 | Private round: run the frozen package on the private test and upload its result file. This machine has no GPU, so decide where to run it: Kaggle with the same models and code, or the CPU here, which is slow | plan with the user |

**Option B (the original plan):** run the two-speech-readings test first on 7 Nov, then the final model. The leaderboard file would be ready about 8 Nov morning, or about 9 Nov if the test wins. Not recommended: the test must gain more than about 3.7 points to pass its rule, which is unlikely, and the package would get larger and slower.

**Not proposed:** larger changes, such as a bigger speech model or short reasoning distilled from a large model. Their payoff is uncertain, and there is not enough time to validate them and still finish the package safely.

### 5. Decisions needed from the user

1. The soup session: let it finish (free hours, result tonight), or stop it?
2. Option A (skip the two-readings test, final model on 7 Nov) or option B?
3. When the large download (about 10-11 GB) and the Docker build may run.
4. Google Drive space for a file of about 12-15 GB, and where to run the private test on 20-23 Nov.

## Soup result (`dangvudinh/lifemate-w3-soup`, complete 4 Nov, about 8.2 h, both GPUs)

Collected at the user's request (4 Nov, 22:35 GMT+7): logs and JSON only, 1.6 MB, in `outputs/w3-soup/`. The adapters stay on Kaggle. All steps exited 0: `e1s2` training 434.7 min (858 steps, 1,716 conversations, 2.0 epochs, peak 13.0 GB), `soup_eval` 54.8 min, `e1s2_eval` 55.7 min.

| Comparison (a - b, 386 samples, paired bootstrap) | a | b | a - b | 95 % interval | random (202) | held-out apps (184) | changed |
|---|---|---|---|---|---|---|---|
| `soup_eval` - `e1_eval` | 65.34 | 62.94 | +2.40 | -0.31 to +5.09 | +2.77 | +1.99 | 12.4 % |
| `e1s2_eval` - `e1_eval` (seed noise) | 64.18 | 62.94 | +1.24 | -2.42 to +4.90 | +3.28 | -1.01 | 19.4 % |
| `soup_eval` - `e1s2_eval` | 65.34 | 64.18 | +1.16 | -1.81 to +4.13 | -0.51 | +3.00 | 14.0 % |

- Soup: 32 samples better than `e1_eval`, 16 worse; buckets A +2.14, B +0.09, C +4.03. Mean 8.43 s per sample, max 24.47 s, none over 30 s (`e1_eval` max 33.33 s). Stops: 345 done, 36 asked, 4 repeat, 1 `max_steps`, no invalid output.
- `e1s2` alone: 64.18; held-out apps -1.01 and bucket B -1.69 against `e1_eval`. A second seed of the same recipe moves the score by +1.24 and changes 1 sample in 5, as Wave 2 found.

**Decision, by rule 1 written before the run: the soup is kept.** The interval includes 0, but the mean is positive (+2.40) and neither half is worse (random +2.77, held-out apps +1.99). Averaging costs nothing at run time: one merged adapter of the same size, and the slowest sample got faster. The soup also beats each copy on its own (+2.40 and +1.16), so the gain is not just one lucky seed. Against `fold2_eval` (62.26, submission 3's recipe) it is +3.08.

**Consequence:** the final all-data model is two copies of the E1 recipe (`--mask-names 0.3`, seeds as in `e1` and `e1s2`), one per GPU in one session, then averaged. Two copies in parallel take about 7.3 h, the same wall time as one. Still open: the user's choice of option A or B (section "Status for the user's review").

### User decisions (4 Nov, about 22:45 GMT+7)

1. "You should choose only one that is the best option": **option A**. The two-readings test is skipped. 7 Nov 07:00 GMT+7: the final all-data model, two seeds of the E1 recipe averaged, then the package run on the 634 public samples for submission 4. `scripts/plans/w3_exp.json` is rewritten for that before launch.
2. "Now you can continue download": the Docker rehearsal resumes. About 15:45 UTC: `kg.py --account main collect w3-e2e-dry --pattern 'models/llm/model\.safetensors$'` (the rest of the dry-run LLM, about 8.4 GB; the ASR file, 1.5 GB, was already complete) and `docker build -f docker/Dockerfile -t lifemate:rehearsal .` (library layers; `models/` still empty) started in parallel. Next: check every file against `sha256.json`, copy the models into `models/`, rebuild (only the last layers change), run the image offline on a few public samples on the CPU.
3. The private round (20-23 Nov): where to run it is decided later by the user.

### Docker rehearsal result (4-5 Nov, no GPU)

- Dry-run models downloaded (main, `w3-e2e-dry`): all 12 files match `sha256.json`. Hard-linked into `models/`; 4.970B parameters (LLM 4.206B, ASR 0.764B).
- `docker build -f docker/Dockerfile -t lifemate:rehearsal .`: exit 0. Image 13.1 GB content (30.6 GB on disk), the libraries alone 4.1 GB. With `--network none` the pinned versions load: torch 2.11.0+cu128, transformers 5.22.1, peft 0.21.2, accelerate 1.15.0.
- Offline CPU run, `--network none`, `LIFEMATE_CPU_DTYPE=bfloat16`, `--limit 3 --budget-s 1200 --hard-s 1500`: both models loaded from `/code/models`, 2 of 3 samples finished (`public_0002` 1,325 s, stopped by the CPU budget after 2 steps; `public_0003` 1,140 s, 5 steps, done). **Both lines are identical to the Kaggle T4 run of the same models (`outputs/w3-e2e-dry/public`): same tool calls, same state hash.** No error.
- The third sample did not run: Claude Code stopped the waiting shell for low memory (the container used about 14 of 15 GB) and the container was then stopped by hand. CPU speed (about 20 min per sample) says nothing about the A30; time was measured on Kaggle (mean 10.6 s, max 28.5 s on a T4).
- Conclusion: the package path works offline end to end. For the final package, only `models/` changes (export of the final model, then the same build).

## Where the soup model loses points, and the 96-99 public scores (5 Nov 2026)

Asked by the user (5 Nov): the fastest ways to raise the score, and how teams reach 96-98. Analysis only: no GPU, nothing launched, nothing downloaded. Scripts in the session scratchpad, run on `outputs/w3-soup/soup_eval/detail.0.jsonl`.

- **Losses of `soup_eval` (65.34, 386 samples, 223 perfect):** right write tools with a wrong value 45 samples, 11.66 points; different write tools 27, 6.99; hash right but read calls or fuzzy text differ 59, 8.03; ask errors (over 10, under 10, other 2) 5.40; empty against non-empty 10, 2.59. Halves: random 69.72, held-out apps 60.53.
- **By transcript accuracy** (correction-turn output against `audio_text`, word level, digits against words counted as errors): exact 95 samples, mean 83.4; 1-2 words off 131, 70.4; 3 or more off 160, 50.5. Mean per-sample WER 11.5 % raw and 11.0 % after the correction turn, which barely corrects. Reading: about 15 points are lost to hearing, about 20 to the language model.
- **The 23 failures with an exact transcript:** if/else branch (0179, 0320, 1017, 1040), a second item missed (0966), time and reference (0188, 1214, 0626), fuzzy text with token-F1 at most 0.6 (0571, 0614, 0915, 1472, 1506, 1527), `end` of `calendar.create_event` (gold has it in 27 of 39 calls, so no rule).
- **No rule gain left:** on validation the model never breaks a read-call habit that the key follows in at least 95 % of training calls.
- **No retrieval shortcut:** the nearest training request (TF-IDF over words and bigrams of the ASR text) has the same tool sequence for 34 % of the random half and 0 % of the held-out half.
- **Gold arguments found nowhere in speech, history, context or earlier tool results:** 82 of 1,545 samples, mostly conversions (currency and airport codes, spoken digits). True oracle cases are rare: `contacts.search.query` 4 of 204 (for example "Cô giáo Mai" for "cô Mai").
- **The public board:** 98.95, 98.66, 98.20 and a pack at 96.5-96.7 were already there on 31 Oct, five days after release. A rule-abiding pipeline published on Hugging Face (`Neeze/lifemate-zac2026`: PhoWhisper-large fine-tuned, Qwen3-4B-Instruct-2507 with LoRA r16, ITN, guard rules, two retrieved examples) reports 61.52 on its 200-sample dev and 49.03 on public. Reading: the 96-99 scores most likely come from methods the Docker round forbids (cloud models at inference, hand transcription of the public clips, reading `state.json`, several ToolEnvs per sample). This cannot be proven from here.
- **Recommendation given to the user:** no more experiments. Final model = mean of four all-data copies of the E1 recipe, trained in two sessions of one account at once from 7 Nov 07:00 GMT+7 (about 9.5 h, 2 copies per session), merged in a third session that also runs the package on public. Expected +0.5 to +1.5 over two copies; not measurable on validation. PhoWhisper-large stays out: 5.75B in total, or 6.20B if the full Qwen3.5-4B checkpoint is counted. Waiting for the user's answer.
- **Score with perfect transcripts (follow-up question, 5 Nov):** least squares of the sample score on "a key word is wrong" (a word of a gold argument, a number or a time word), "only other words wrong", request length, gold call count, history turns and held-out app, 2,000 bootstrap draws: perfect transcripts would give **81.9 (95 % 74.6 to 88.6)** against 65.34. Effects per sample: key word wrong -26.1 (-37.8 to -13.5), only other words wrong -19.2 (-28.3 to -9.5), held-out app -9.2. Hearing costs about 17 of the 35 lost points and the language model about 18, so a perfect ASR alone would not approach 96-98. Each point of ASR WER is worth about 2 points of score (16.6 / 8.87).
- **Why 8.87 % WER still costs so much (follow-up question, 5 Nov):** on the 386 validation final turns, with `asr_eval`'s normaliser: 23.1 words per request, WER 10.7 % (8.87 % is over all 5,036 turns, short replies included), 22 % of requests exactly right, 27 % with four or more wrong words. Numbers heard right 95 %, names 85 %, English words 69 %. The 80 % of requests with every number, name and English word right score 70.3; the other 20 % score 45.7.

## ASR improvement plan (5 Nov 2026, the user's request: "the most appropriate ASR improvements at all costs without violating the rules")

No GPU used, nothing launched or downloaded. Analysis on the `exp7` out-of-fold transcripts of all 1,545 final requests.

- **Misheard words, final requests:** 2,869. Kinds: other words 71 %, words used in gold arguments 10 %, English words 8 %, number/time words 6 %, names 5 %. 504 of 1,545 requests have at least one misheard key word.
- **Where the right key word is visible to the agent without extra calls:** results of the gold path's read calls 46 %, earlier turns 32 %, app/tool descriptions 5 %, user profile 3 %, nowhere 13 %. By kind: names 49 % read results, 30 % history, 5 % profile (85 % visible); English words 40 % history, 31 % read results, 6 % descriptions (77 %); answer words 77 % read results, 22 % history.
- **Text-only snapping is weak:** replacing transcript spans by tone-insensitive similar phrases from history tool results, gold read results and the profile (no audio): threshold 0.85 gives names 88.2 to 89.3 %, English words 74.8 to 75.9 %, requests with every key term right 1,263 to 1,281, WER 9.21 to 9.44 %; 0.80 raises WER to 10.42 %. The correction has to re-decode the audio with the candidates.
- **Prior art (searched 5 Nov):** Apple, arXiv 2409.15353: first pass, entity detection, phonetic retrieval from a personal database, second pass with the candidates: up to -30.2 % WER and -73.6 % named-entity error rate on a voice-assistant task. Raghuvanshi et al. 2019 (ACL D19-3011): phonetic + character retrieval of names, +40.8 % accuracy in production. KWS-Whisper (arXiv 2309.09552) and CB-Whisper (LREC-COLING 2024): entity lists as Whisper prompts, trained with reference words in the prompt. DSTC11 speech-aware DST (arXiv 2212.08704, 2308.15053): explicit ASR error correction, proper-noun post-processing, TTS augmentation. HyPoradise (NeurIPS 2023): N-best generative error correction. Whisper-LM (arXiv 2503.23542): KenLM 5-gram fusion with fine-tuned Whisper. TTS augmentation for rare words (arXiv 2601.00935 and others): mix with real audio, vary voices. Spoken function-calling benchmarks (BFCL Audio; arXiv 2608.05126): proper nouns and numbers are the main loss of ASR cascades.
- **Plan (recommended):** (1) context-aware decoding: pass 1 with a prompt from history, profile, app names and an English-word list; pass 2 after the agent's own read calls, re-decoding with phonetically retrieved candidates from their results, then continuing with the corrected request (no extra calls); PhoWhisper-medium LoRA re-trained with such prompts (true entities, distractors, prompt dropout). (2) TTS augmentation with voice cloning from train clips (VieNeu-TTS, licence to confirm), synthetic requests rich in names, English words, numbers, phones, emails, about 1:1 with real audio. (3) Beam 5 + domain 5-gram shallow fusion. (4) Deterministic normaliser for spoken digits and e-mail addresses. Measured on out-of-fold transcripts of all train turns (WER, name/English/number recall, share of requests with every key term right), then one end-to-end run on the 386 validation samples. First GPU step from 7 Nov on acc2: the saved `exp7` fold adapters decode their held-out clips with context prompts, no retraining.
- **Out:** pseudo-labelling public audio (rule: no labelling of public_test to train), PhoWhisper-large (5.75B, or 6.20B with the full Qwen3.5-4B checkpoint) and ChunkFormer-large-vie (CC BY-NC 4.0) unless the organisers confirm.

## Third Kaggle account (5 Nov 2026, the user's request)

- `acc3` = `chmchm1201`, added to `~/.kaggle/kg_accounts.json` with its own token file (mode 600, never printed). `kg.py --account acc3 whoami` passes; quota GPU 0 / 30 h, TPU 0 / 20 h, reset 7 Nov 00:00 UTC.
- Uploaded `chmchm1201/lifemate-code` and `chmchm1201/lifemate-data` (both ready). Any other input (exp7 transcripts, exp9 adapter, quan weights, Wave outputs) must be uploaded to acc3 before an acc3 kernel attaches it.
- Remaining this week: main 1.72 h, acc2 1.63 h, acc3 30 h. Not yet tested: whether acc3 is phone-verified (needed for GPU); the first acc3 GPU push will show it.

## Context-aware decoding (A) and synthetic voices (B): design, written before any run (5 Nov 2026, 02:35 GMT+7)

The user's request (5 Nov): "Try applying the Context-aware re-transcription and Synthetic Voices methods to improve the current ASR results. I want you to test these two methods independently. If both show positive improvement, then combine them and re-test to see if the results meet expectations. All experimental designs, pipelines, and results must be documented in detail in your log.md." GPU: acc3 (`chmchm1201`, 30 h until the 7 Nov 00:00 UTC reset, 30 h more after it), main's last 1.72 h before the reset, acc2's 30 h from 7 Nov.

### Baseline and measurement

- **Baseline:** `exp7` out-of-fold transcripts (`outputs/exp7/asr_medium/medium_train.json`): PhoWhisper-medium + LoRA r32, 5 epochs, 3 folds by sample (`sample_folds`, seed 2026), 5,036 user clips. Every comparison uses these folds, so each clip is decoded by a model that never trained on its sample.
- **Tool:** `python -m lifemate.asr_compare <baseline> <new>` (new module): `asr_eval`'s normalised WER, recall of names, English words and numbers, share of latest requests with every key term right (`critical_ok`), share of exact clips, clips fixed and broken; slices: all turns, latest requests, earlier turns, latest requests of the 386 validation samples and of each half. 95 % intervals from 2,000 bootstrap draws of whole samples.
- **Baseline numbers** (latest requests, 1,545): WER 9.21 %, names 88.2 %, English words 74.8 %, numbers 98.4 %, `critical_ok` 73.9 %, exact 29.1 %. All turns: WER 8.87 %.
- **Run-to-run noise, for scale** (`medium10` against `exp7`, two trainings of the same data): all turns -0.16 (-0.38 to +0.03), latest requests +0.05 (-0.28 to +0.37), names +1.4 points, `critical_ok` +1.2 points.

### Method A: context-aware re-transcription

Pipeline (code: `asr_context.py`, `asr.py`, `asr_ctx_eval.py`, `asr_train.py --context`):
1. **Candidate phrases**, from what the agent sees before the turn: user profile values; earlier assistant replies (runs of capitalised words that do not start a sentence, and non-Vietnamese words); string values of earlier tool-call arguments and tool results. Skipped: ids (`alm_01`), URLs, e-mail addresses, ISO dates, clock times; strings over 6 words keep only their capitalised runs; a leading house number is cut ("12 Nguyễn Huệ" gives "Nguyễn Huệ"). For the latest request, the second pass adds the results of read calls (catalog `kind` = read; writes are left out because their results echo their own arguments). In the offline test the gold path's read results stand in for the agent's own.
2. **Selection:** each phrase is compared, without case and tone marks, with every run of the first transcript of about its length (difflib ratio). Kept from 0.5 (2+ words) or 0.6 (single words), closest first, at most 20 phrases and 150 Whisper tokens, joined by ", ".
3. **Decoding:** the selection goes into Whisper's previous-text prompt (`<|startofprev|>` prompt `<|startoftranscript|><|vi|><|transcribe|><|notimestamps|>`). Prompts of different lengths in one batch are padded on the left and masked, with positions counted from each clip's first real token. Checked on CPU: six clips give the same text batched and one by one.
4. **Passes per clip:** `none` (plain, as today); `ctx` (profile + earlier turns, matched against the `none` text); `reads`, latest requests only (`ctx` pool + read results, matched against the `ctx` text).
5. **At inference** (only if A is kept): earlier turns get `none` then `ctx`; the latest request gets `none` then `ctx`, and the agent starts on the `ctx` text; after its read calls return, `reads` decodes again and, if the text changed, the agent's prompt is rebuilt with the new request and it continues. No extra tool calls.

Offline coverage with `exp7` texts as the first pass (all 1,545 latest requests; `pool_stats.py`, `pool_miss.py` in the session scratchpad): of 368 misheard names and English words, 261 are among the candidate phrases, 27 only in strings the extractor skips, 80 nowhere the agent can see. The prompt holds 110 of the 368 (30 %) on the `ctx` pass and 216 (59 %) on the `reads` pass. Prompts average 52 tokens (`ctx`) and 70 tokens (`reads`, p99 143); 86 % of their words are not in the request, so the model has to ignore most of them. Thresholds 0.6/0.7 would give 47 % at 36 tokens, 0.7/0.8 37 % at 14 tokens. Text-only replacement without the audio was already measured weak (section above), so the prompt has to work through re-decoding.

Two tests, same folds and clips:
- **A0, no retraining:** each `exp7` fold adapter decodes its held-out fold with the three passes (`asr_ctx_eval`). Main's last 1.72 h before the reset, which would otherwise expire. Fine-tuning without prompts often makes Whisper ignore or misuse them, so A0 may fail even if A1 works.
- **A1, retrained with prompts:** the `exp7` recipe (PhoWhisper-medium, LoRA r32 alpha 64 on q/k/v/out/fc1/fc2, 5 epochs, lr 3e-4 linear, batch 8, SpecAugment 0.05, seed 2026), plus prompts. Each clip's prompt is chosen against its `exp7` out-of-fold transcript (what a first pass looks like on unseen audio). Each epoch draws again: no prompt for 20 % of clips; latest requests get the `reads` prompt half the time, else `ctx`. Loss on the transcript only, never on the prompt. Checked on CPU: with empty prompts the new loss path equals the old one exactly (0.0065717 both, 93 scored tokens both). The epoch check uses the prompts the clip gets at inference. `--max-hours 2.0`, so the step schedule ends the run, not the clock. After training, the held-out fold is decoded with the three passes, the first pass by the new model itself. acc3, folds 0 and 1 in one session, fold 2 and the all-data model (needed only if A is kept) in a second.

**Decision rules for A (fixed now):**
- **Positive** if, on latest requests, the `reads` pass beats `exp7` with the WER interval entirely below 0 and `critical_ok` up by at least 2 points, and nothing gets worse without useful context: the `none` pass of A1 on latest requests and the `ctx` pass on earlier turns must not raise WER by more than 0.3 points (the noise scale above).
- If A0 is positive too, A1 is used only if its `reads` pass beats A0's on latest-request WER (interval below 0); otherwise A0 is the cheaper choice (no retraining).
- The offline result uses gold read results, so it is an upper bound. If A is positive, the end-to-end run decides: pass 2 inside the agent loop, soup LLM, the 386 validation samples, the fold model that did not see each sample. Kept for the final package if the validation mean is up and neither half is worse (rule 1), and the time per sample stays under 30 s at A30 speed.

### Method B: synthetic voices (design added 5 Nov 2026, 02:55 GMT+7, before any B result)

- **Rule check:** "Synthetic data may be generated with other services or models (LLM, TTS, ...) during development, but these must not be used at inference." The TTS runs only in Kaggle development kernels and is never in the package.
- **TTS:** VieNeu-TTS v3 Turbo (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, Apache-2.0 per its model card and the `vieneu` wheel's licence, 0.1B, trained from scratch on about 10,000 h of Vietnamese and English; SDK `vieneu` 3.8.3 of 23 Sep 2026). 48 kHz output, resampled to 16 kHz. Cloning from a 3-8 s clip (`add_voice`, denoised), batched synthesis per voice (`infer_batch`), watermark off. 23 preset voices cover the North, Central and South. The older VieNeu-TTS-0.3B is CC BY-NC and is not used; F5-TTS Vietnamese models are non-commercial and are not used.
- **Texts** (`scripts/make_synth_asr.py`, seed 2026, `package_data/synth_asr/texts.json`): every train user clip's reference text is a template. Swapped: Vietnamese and foreign person names, places, brand-like names (generated compounds such as "Oakwood" or "MinhMart"), flight codes, numbers (hours stay 1-12, minutes in steps of 5, temperatures 16-32, days 1-28) and 30 % of English words (the rest keep their place, so the sentence stays natural and only the voice changes). Kept: acronyms (SMS, SJC, QR), real app names (Zalo, Grab, MoMo), countries, languages after "tiếng". A capitalised single word that does not look like a name is left alone (song and book titles). Values come from generic lists written in the script or from samples of the same fold. One text per clip with something to swap, a second one with probability 0.5, and a copy with a new voice for 25 % of clips with nothing to swap: **4,515 texts**, 2,761 with swaps; folds 1,571 / 1,499 / 1,445.
- **Voices:** groups of 8 texts share a voice: 80 % cloned from a train clip of 3-8 s of the same fold, 20 % presets; 437 voices in all.
- **Audio** (`lifemate.synth_tts`): level scaled to a random peak of 0.3-0.95, white noise at 20-40 dB SNR on half the clips, 16 kHz 16-bit WAV.
- **Filter** (`lifemate.synth_filter`): the base PhoWhisper-medium (no adapter) transcribes every synthetic clip; clips above 0.4 normalised WER against their text are dropped (skipped or garbled words). The WER distribution goes in this log.
- **Training (B):** the `exp7` recipe plus the kept synthetic clips of the other two folds (about 3,000, close to 1:1 with the 3,300 real clips), 5 epochs over the union, so about twice `exp7`'s steps (for scale: `medium10`, twice the epochs on real clips only, gave -0.16). Evaluated on real held-out clips only, plain decoding, against `exp7`.
- **Smoke test first:** 12 voices on main's leftover hours (`tranbadat/lifemate-b-tts-smoke`), to check the install, the speed and that the speech model can follow the clips, before acc3 spends hours.

**Decision rule for B (fixed now):** positive if latest-request WER falls with its interval entirely below 0, or `critical_ok` on latest requests rises by at least 2 points while latest-request WER does not rise; in both cases earlier turns may not rise by more than 0.3 points.

### Combination C

Only if A and B are both positive: A1's recipe trained on real plus B's kept synthetic clips, measured against `exp7`, A1 and B with the same tool, then end-to-end. A synthetic clip gets a context prompt built like a real one: the pool of its source clip (profile, earlier turns and, for a latest request, the gold read results) plus the values inserted into it, matched against the filter's base-model transcript, with the same 20 % prompt drop. **C is kept over A1 or B alone** if its `reads`-pass latest-request WER beats both with the interval below 0 against the better of the two, or ties on WER while `critical_ok` is at least 1 point higher; otherwise the simpler of the positive methods stays.

### End-to-end (only for a positive method)

`infer.py --relisten-asr auto:<run>/fold{fold}/best` (code written 5 Nov): each validation sample uses the fold model that never saw it; pass-1 (`ctx`) transcripts from the offline run; the second pass inside the agent loop as described above (unit-tested with a scripted agent: one restart, a repeated read is answered from memory and logged once). Two runs on the same session: `ctx` transcripts without the second pass, and with it. Baseline: `soup_eval` (65.34). The soup adapters live on acc2 and the A1 adapters on acc3, so one side is copied to the other account before this run.

(The section times above were corrected at 03:35 to the times the text was first written, from the session record: the A design at 02:35, the B design at 02:55. The first run, A1, was pushed at 02:38, A0 at 02:41, and the first B smoke test at 02:50.)

## A0 result: context prompts with the `exp7` adapters, no retraining (5 Nov 2026)

Run `tranbadat/lifemate-a0-ctx` (main, 2×T4, pushed 02:41 GMT+7, complete 03:00, code build 02:35:48). Plan `scripts/plans/a0_ctx.json`: GPU0 `asr_ctx_eval --adapter auto:asr_medium/fold{fold}/best --fold 0 --fold 2`, GPU1 the same with `--fold 1`; batch 16. Times per fold: `none` about 5 min (1,633-1,741 clips, including the model load), `ctx` about 3 min, `reads` about 1.4 min (515 clips); GPU0 20.9 min for two folds, GPU1 11.6 min. Outputs collected (JSON and log, 12 files) to `outputs/a0-ctx/a0/`. Comparison: `python -m lifemate.asr_compare outputs/exp7/asr_medium/medium_train.json outputs/a0-ctx/a0:<pass> --rounds 1000`, rows in `outputs/a0-ctx/compare/`.

**Check of the pipeline:** the `none` pass equals `exp7` (same adapters): all turns 8.87 to 8.86, no clip changed its exact status. The batched decoding with masks and positions gives the old text.

| Slice (turns) | Pass | WER `exp7` → A0 | Change (95 %) | Names | English words | Numbers | `critical_ok` | Exact (fixed / broken) |
|---|---|---|---|---|---|---|---|---|
| Latest requests (1,545) | `ctx` | 9.21 → 9.13 | -0.08 (-0.26 to +0.10) | 88.2 → 88.2 | 74.8 → 77.9 | 98.4 → 98.7 | 73.9 → 74.9 | 29.1 → 29.2 (+34 / -33) |
| Latest requests (1,545) | `reads` | 9.21 → **8.70** | **-0.51 (-0.69 to -0.33)** | 88.2 → **91.6** | 74.8 → **81.8** | 98.4 → 98.1 | 73.9 → **79.9** | 29.1 → 30.6 (+51 / -28) |
| Earlier turns (3,491) | `ctx` | 8.55 → 8.41 | -0.14 (-0.27 to -0.01) | 84.0 → 85.0 | 81.4 → 82.8 | 96.2 → 96.2 | 81.0 → 82.3 | 54.9 → 55.2 (+63 / -55) |
| All turns (5,036) | `reads`, else `ctx` | 8.87 → 8.55 | -0.32 (-0.43 to -0.21) | 86.0 → 88.2 | 78.0 → 82.3 | 97.4 → 97.2 | 78.1 → 81.3 | 47.0 → 47.6 |
| Latest, validation 386 | `reads` | 10.66 → 9.97 | -0.69 (-1.11 to -0.30) | 85.4 → 92.9 | 69.2 → 78.1 | 95.2 → 95.2 | 67.6 → 76.8 | 21.5 → 24.4 (+16 / -5) |
| Latest, random half (202) | `reads` | 10.71 → 9.79 | -0.92 (-1.41 to -0.43) | 84.0 → 93.9 | 67.2 → 75.0 | 96.5 → 96.5 | 68.3 → 75.4 | 21.8 → 25.7 |
| Latest, held-out apps (184) | `reads` | 10.60 → 10.16 | -0.44 (-1.06 to +0.16) | 87.4 → 91.6 | 71.6 → 81.7 | 80.0 → 80.0 | 66.7 → 78.8 | 21.2 → 22.8 |

- **Per fold** (latest requests, `reads`): fold 0 -0.15 (-0.47 to +0.15), `critical_ok` 76.1 → 80.8; fold 1 -0.77 (-1.07 to -0.47), 72.8 → 81.7; fold 2 -0.63 (-0.95 to -0.32), 72.8 → 77.2. All three move the same way.
- **Prompt sizes** (Whisper tokens): `ctx` mean 46.4, median 37, p99 138, empty for 51 of 5,036 clips; `reads` mean 75.1, median 71, p99 148, never empty.
- **Dropped words**, a known risk of Whisper prompts (the model may treat the start of the audio as already said): latest requests whose text has fewer than 85 % of the reference's words: `exp7` 6, `reads` 8 of 1,545; below 70 %: 2 and 2. The first three words were right in `exp7` and wrong after `reads` for 32 requests, the reverse for 31. One clear case: "Đặt báo thức, à không, đặt cho tôi buổi học..." lost its self-correction ("Đặt cho tôi buổi học..."). Rare, not a trend.
- **Examples fixed** by `reads`: "Westgame Môn" → "Westgate Mall", "Sophia Martin" → "Sophie Martin", "liền nối dọc London" → "Luyện nói giọng London", "Bến Đình Kiều" → "Bến Ninh Kiều", "cơm nắm" → "cơm nấm". **Broken:** "dùm" → "giùm", "trên lịch" → "tiên lịch", "Anh Mark" → "Aình Mark", "tô hoài" → "Tu hoài".

**Decision (rule A, fixed before the run): A0 is positive.** The `reads` interval is entirely below 0 (-0.69 to -0.33), `critical_ok` rises by 6.0 points (rule: 2), and nothing gets worse without useful context (`none` unchanged; `ctx` on earlier turns -0.14). The gain comes almost all from the read results: the `ctx` pass alone is within noise on latest requests. The read results are the gold path's, so this is an upper bound; the end-to-end run below uses the agent's own reads. A1 (retrained with prompts, running on acc3 since 02:38) is compared with A0 when it ends, by the rule written above.

## B smoke test: install fixed, then speed and intelligibility (5 Nov 2026)

- **First attempt** (`tranbadat/lifemate-b-tts-smoke` version 1, pushed 02:50, failed 03:00 after 4 min on both GPUs): `pip install vieneu[cuda]==3.8.3` pins `torch==2.8.0` and `torchaudio==2.8.0` and replaced the image's torch 2.11.0, but left torchvision 0.26.0 (built for 2.11). `transformers` imports torchvision on `from transformers import PreTrainedModel`, which failed with "operator torchvision::nms does not exist". Nothing was synthesised.
- **Fix:** install `vieneu==3.8.3` without the `cuda` extra (its base package is torch-free; the v3 Turbo GPU engine uses whatever torch is installed, here the image's 2.11.0 with matching torchvision and torchaudio), plus `transformers==4.57.6`, `--no-pip`. `synth_tts` also got `--dtype` (default `auto`), a smoke mode that takes half of its voices from the presets and half from cloned voices (cloned voices sort last, so the first attempt would have tested presets only), and a manifest rewrite after every voice so a run stopped by its time cap keeps all finished clips.
- **Second attempt** (version 2, pushed 03:13, complete 03:16, both GPUs exit 0 after 1.8 min): GPU0 `--dtype auto` (it chose bfloat16, emulated on T4), GPU1 `--dtype float16`. Shard 0: 168 clips (144 preset, 24 cloned), 0 failed, 11.6 min of audio, 12.7× real time; shard 1: 128 clips, 0 failed, 9.5 min of audio, 10.3×. Preset voices run about 19× real time (large batches); cloned voices cost about 8 s per voice for enrolment (denoise, speaker embedding, codec), so groups of 8 run near 60 clips per minute. Mean clip 4.1-4.5 s.
- **Intelligibility** (80 clips downloaded, 12 MB, `outputs/b-tts-smoke/`; transcribed on CPU in 3.9 min with the packaged fine-tuned PhoWhisper-medium `models/asr`; script `smoke_wer.py` in the session scratchpad; rows in `outputs/b-tts-smoke/smoke_wer.json`): normalised WER bfloat16 presets 5.1 %, bfloat16 cloned 7.1 %, float16 presets 6.3 %, float16 cloned 3.2 %; no clip above 0.4. The errors fall on the inserted rare words, for example "CTX43" heard as "xe tấy bốn ba", "GònHouse" as "còn hầu", "Rachel" as "dây chiều", which are the words the synthetic data is meant to teach. Some English swaps make odd sentences ("uống party C" for "uống vitamin C"); acoustically harmless, left as they are. No difference between the two number formats beyond noise, so the full run keeps `auto`.
- **Expected cost of the full set:** about 452 cloned voices × 8 s + 900 preset clips ≈ 33 min per GPU with two shards, plus 3-4 min of set-up.

## Runs launched after A0 (5 Nov 2026, 03:18-03:25 GMT+7)

**A0 end-to-end** (`dangvudinh/lifemate-a0-e2e`, acc2, pushed 03:18, cap 1.55 h, acc2's 1.63 h that expire at the 7 Nov reset). acc2 holds the soup adapters, so the ASR side was copied: the three `exp7` fold adapters (`asr_medium/fold{0,1,2}/best`, 136 MB each, 408 MB, downloaded from `tranbadat/lifemate-exp7`) and the merged A0 `ctx` transcripts of all 5,036 clips (`a0_ctx_train.json`), uploaded as the private dataset `dangvudinh/lifemate-asr-a0`. Inputs: `dangvudinh/lifemate-w2-e1e2` (`e1/adapter`), `dangvudinh/lifemate-w3-soup` (`e1s2/adapter`), the new dataset, code built 03:17. Plan `scripts/plans/a0_e2e.json`, both runs with `soup_eval`'s exact settings (`--split train --ids-file splits --budget-s 60 --denoise`, soup `--adapter auto:e1/adapter,auto:e1s2/adapter`, default package upgrade):
- GPU0 `a0_ctx_eval`: `--transcripts auto:a0_ctx_train.json`: every turn decoded with the `ctx` prompt, no second pass.
- GPU1 `a0_relisten_eval`: the same plus `--relisten-asr auto:asr_medium/fold{fold}/best`: the second pass inside the agent loop after its first read calls, with each sample's own fold model.
Baseline: `soup_eval` 65.34 (plain `exp7` transcripts, same 386 samples, same LLM). Kept by rule 1 (validation mean up, neither half worse) if the time per sample stays within the limit.

**B full synthesis** (`tranbadat/lifemate-b-tts`, main, pushed 03:25, cap 1.0 h, main's last hours before the reset): `texts.json` of 4,515 texts re-uploaded to `tranbadat/lifemate-synth-texts` first (version 1 lacked the `new` field that C needs). Plan `scripts/plans/b_tts.json`, two shards, one per GPU, `--dtype auto`, same packages as the smoke test. The audio (about 5.4 h, about 0.6 GB of 16 kHz WAV) is then copied to acc3 as a private dataset, because the B training runs on acc3 and Kaggle kernels of one account cannot read another's private outputs.

## A1 did not run: acc3 has no GPU and no internet (found 5 Nov 2026, 03:30 GMT+7)

`chmchm1201/lifemate-a1-ctx-s1` and `-s2` (pushed 02:38-02:42) ended with status ERROR after 15.0 and 11.6 min. Their logs (`outputs/a1-ctx-s1/`, `outputs/a1-ctx-s2/`) show no `nvidia-smi` GPU line (main's runs list two Tesla T4), and every network call failed with "Temporary failure in name resolution": `pip install -U transformers peft accelerate` (pypi.org) and the PhoWhisper-medium download (huggingface.co), so `asr_train` stopped at the model load (exit 1 on all four tasks). acc3's quota still shows 0.00 h of GPU used. Kaggle gives GPUs and internet only to phone-verified accounts, so acc3's kernels ran CPU-only and offline. Nothing was trained; no GPU hours were spent. The A1 plans and the code on acc3 are unchanged and ready to push again once the account is verified. Until then, A1 and the B training have no GPU: main and acc2 have under 1 h left together before the 7 Nov 00:00 UTC reset, after the TTS and A0 end-to-end runs.

## B full synthesis result (`tranbadat/lifemate-b-tts`, complete 5 Nov 2026, 03:53 GMT+7)

Both shards exit 0 (GPU0 23.9 min, GPU1 24.4 min), bfloat16 on both: **4,515 of 4,515 clips, 0 failed**, 437 voices (219 + 218), 5.66 h of audio, mean 4.51 s (0.96 to 20.66 s); folds 1,571 / 1,499 / 1,445; 925 clips in preset voices; 2,761 clips carry inserted values (`new`). Speed fell from about 19× real time at the start (preset voices, large batches) to 7.7-8.2× over the whole run (cloned voices, groups of 8). Main's hours used by B so far: about 0.1 h (two smoke tests) and 0.45 h (this run).

Collecting: `kaggle kernels output` lists files 20 per page by default and returned only `jobs.json` for this run of 4,500+ files; with `--page-size 200` the manifests and log came down. `kg.py collect` now always passes `--page-size 200`. The audio (about 650 MB of 16 kHz WAV) is being downloaded to `outputs/b-tts/synth/` to be uploaded as a private dataset on the account that runs the B training (acc3 once phone-verified, otherwise acc2 after the reset).

## A0 end-to-end result: not kept (`dangvudinh/lifemate-a0-e2e`, complete 5 Nov 2026, about 04:30 GMT+7)

Both runs exit 0 (GPU0 `a0_ctx_eval` 60.9 min, GPU1 `a0_relisten_eval` 75.3 min). Collected (JSON, JSONL, log) to `outputs/a0-e2e/`. Compared with `python scripts/compare_runs.py <run> outputs/w3-soup/soup_eval` (paired bootstrap, 20,000 draws):

| Run | Score | − `soup_eval` (95 %) | Random half (202) | Held-out apps (184) | Samples changed | Mean / max seconds (T4) |
|---|---|---|---|---|---|---|
| `soup_eval` (plain `exp7` transcripts) | 65.34 | | 69.72 | 60.53 | | 8.43 / 24.47 |
| `a0_ctx_eval` (`ctx` transcripts, no second pass) | 64.12 | -1.22 (-3.41 to +0.97) | +1.20 (-1.58 to +4.13) | **-3.88 (-7.39 to -0.70)** | 27 (11 up, 16 down) | 8.73 / 32.56 |
| `a0_relisten_eval` (plus the second pass in the agent loop) | 64.66 | -0.68 (-2.83 to +1.44) | +1.16 (-1.63 to +4.08) | -2.70 (-6.05 to +0.43) | 26 (12 up, 14 down) | 10.98 / 43.33 |

`a0_relisten_eval` − `a0_ctx_eval`: +0.54 (-0.93 to +2.03).

**Decision (rule 1, fixed before the run): A0 is not kept.** The validation mean is lower and the held-out-apps half is worse in both runs.

**What the second pass did, measured inside the agent loop:** it restarted the agent on 87 of 386 samples (the re-decoded text differed in all 87). On those 87 latest requests, WER `ctx` 12.79 % → second pass 11.04 % (the offline pass with gold reads: 10.96 %); requests with every key term right 40 → 48 of 66 (gold reads: 51). So the agent's own reads give almost all of the offline gain: the speech side works as designed. Cost: those samples took 17.44 s on average against 9.10 s for the others (the restart prefills the whole prompt again, plus one Whisper decode), max 31.3 s on T4.

**Why the score does not follow** (`e2e_diag.py` and `keyword_shift.py` in the session scratchpad):
- Score changes do not track transcript quality. Of 27 samples whose score changed in `a0_ctx_eval`, several lost points with a better transcript: `train_1477` (name "Chen Wang" fixed to "James Wong", then the model logged 90 instead of 120 minutes, 0.67 → 0), `train_1312` ("Hai từ" fixed to "Hai giờ", then no call at all, 1 → 0), `train_1100` (the only change was a removed full stop, then `alarm.list` skipped and a different time, 1 → 0). Some gained with a worse one: `train_0931` (the self-correction "Đặt báo thức, à không," dropped by the prompt, and the agent then asked the right question, 0.5 → 1). One real prompt error: `train_0991` "cổng" → "cửng", the agent asked for the lock (1 → 0). Any change in the input text flips borderline samples both ways; with about 26 changed samples, these flips decide the difference.
- The fixes rarely touch the words the score depends on. With the 5 Nov definition (a word of a gold argument, a number or a time word), validation requests with a key word wrong: `exp7` 124, `ctx` 124, second pass 117, gold reads offline 114 (of 386). Predicted change from the 5 Nov regression (-26.1 points for a key word wrong, -19.2 for other words only): `ctx` +0.15, second pass +0.62, gold reads +0.73 points. Names fixed by the context are mostly not argument values (the agent finds the entity by id) or the agent already resolved them through its search.
- So the expected gain of A is below about +0.7 points, while the paired test on 386 samples resolves about ±2.2 points; A also adds 2.5 s per sample on average and a 30 s risk on restarted samples.

**Consequences for the rest of the plan:**
- **A1 is dropped.** Retraining with prompts could only add to an ASR gain whose score value is at most about +0.7 even with perfect reads; it cannot pass rule 1 in a detectable way and would cost about 5 GPU-hours plus an end-to-end run.
- **B continues** (the user asked for both methods; the audio is ready). Added now, before any B training result: B is judged first on the speech metrics (rule above) and on the predicted change from key-word shifts on the 386 validation requests (`keyword_shift.py` method); an end-to-end LLM run is spent only if that predicted change is at least +1.0 point, since below that the end-to-end test cannot separate it from noise. The B plans already decode each B fold with the context passes (`b_ctx`), which gives the combination "B + context decoding" without extra training if B is positive.

## B audio copied off main (5 Nov 2026, 04:40-04:50 GMT+7)

Downloading the 4,515 WAV files one by one (`kaggle kernels output --page-size 200`) ran at about 70 files per minute (each file is a separate request). Faster route: `lifemate.pack_outputs` (new module) in a CPU-only kernel on main (`tranbadat/lifemate-b-pack`, `--no-gpu`, no GPU quota), attached to `tranbadat/lifemate-b-tts`, stored the folder in one zip (4,520 files, 654.3 MB, 2.9 min); the zip downloaded in 75 s. The per-file download was stopped at 3,546 files and its partial copy deleted. Unpacked into `outputs/b-synth-audio/` after a path check: 4,515 WAV (16 kHz mono PCM_16), both manifests, none missing. Staged for upload as a private dataset (`outputs/b-synth-stage/`: the two manifests and `synth/`); `synth_keep.json` from the filter run (`tranbadat/lifemate-b-filter`, running) is added before the upload. `asr_train --synth-keep` now also takes `auto:synth_keep.json`, so the training sessions read the filter's list from the dataset instead of each running the filter again (plans `b_synth_s1.json`: folds 0 and 1, each followed by its `b_ctx` context passes; `b_synth_s2.json`: fold 2 with its passes, and the all-data model on the second GPU, which is used only if B is kept).

## B filter: the base model is the wrong judge; changed to the fold models (5 Nov 2026, before any B training)

**Base-model filter** (`tranbadat/lifemate-b-filter`, main, pushed 04:38, 21.1 min on one T4, `synth_keep.json` in `outputs/b-filter/`): 4,515 clips, normalised WER p10 0.04, median 0.333, p90 2.091, mean 0.779; **kept 2,464 (55 %)** at 0.4. The audio is not the cause:
- 1,583 transcripts are at least 1.5× longer than their text: the untuned PhoWhisper-medium falls into repetition loops ("Tài xế tới chưa em?" → "tài xế tới chừa em tại xế tới chừa em tại xế tới").
- It mangles English words and names ("Mark giùm anh mấy cái bill" → "mặc dù anh lấy tiền bìu", "playlist" → "pờ lất"), exactly the words B is meant to teach, so a base-model filter removes the most useful clips first. Short clips suffer most (under 3 s: median 0.57, 42 % kept; 6 s and over: median 0.16, 76 % kept).
- On the same 80 texts, the packaged fine-tuned model scored 0.061 mean WER on the smoke-test audio; the base model scores 0.856 on the full-run audio. For scale, `exp7`'s first evaluation of the untuned model on real held-out clips was 38.9 % WER.

**Change (decided now, before any B training result):** each synthetic clip is judged by the `exp7` model of its source text's fold (`--adapter auto:asr_medium/fold{fold}/best`), which never trained on that text, with the same 0.4 threshold. Fold models are trained on the other two folds' real transcripts; the only path from those into B's training sets is a keep/drop decision on clips of a different fold, which carries no evaluation information. The clip's transcript from this model (`hyp`) is also what combination C would match prompts against, the same kind of first pass as the `exp7` out-of-fold texts used for real clips. `synth_filter` now takes `--adapter`, `--fold`, `--part` and `--merge` (checked on CPU on 12 clips: per-fold parts and the merge give the same ids, WER and texts). Run: `tranbadat/lifemate-b-filter2` (main, pushed 05:05, cap 0.35 h, plan `scripts/plans/b_filter2.json`: GPU0 folds 0 and 2, GPU1 fold 1, then the merge), inputs `tranbadat/lifemate-b-tts` and `tranbadat/lifemate-exp7`.

**Fold-model filter result** (`tranbadat/lifemate-b-filter2`, complete 05:14, GPU0 8.4 min for folds 0 and 2, GPU1 5.2 min for fold 1, merge 0.0 min; `outputs/b-filter2/`): normalised WER p10 0.00, median 0.059, p90 0.25, mean 0.097. **Kept 4,371 of 4,515 (96.8 %)**: fold 0 1,516 of 1,571, fold 1 1,456 of 1,499, fold 2 1,399 of 1,445; 5.54 h of audio; 2,655 kept clips carry inserted values. The 144 dropped clips: 136 cloned voices (83 under 3 s), 8 presets. They are mostly real TTS failures, for example syn_00984, where the TTS read only the last part of the sentence ("Cô ra tiệm vàng bán nhẫn. Tắt tivi với mấy quạt tầng một, coi luôn giá nhẫn..." → "Coi luôn giá nhẫn điện mua vô nhiêu?"), and short clips whose English word came out unrecognisable ("Có podcast Nhà giả kim" → "Có podcast dày dạy giùm"). Main's B use so far: about 0.1 h (smoke tests) + 0.45 h (synthesis) + 0.45 h (base filter) + 0.3 h (fold filter); main has about 0.1 h left before the reset.

**Upload:** the private dataset `lifemate-synth-audio` (the two manifests, `synth/` with 4,515 WAV, the merged `synth_keep.json`) goes to both acc2 and acc3, so that the B training (plans `b_synth_s1.json` and `b_synth_s2.json`, `--synth-keep auto:synth_keep.json`) can start on whichever account has a GPU first: acc3 once its phone number is verified, otherwise acc2 after the 7 Nov 00:00 UTC reset.

**Uploads done (05:25 GMT+7):** `dangvudinh/lifemate-synth-audio` and `chmchm1201/lifemate-synth-audio`, both ready. **Tool for B's end-to-end gate:** `python -m lifemate.keyword_gain <baseline> <new>` (new module; the `keyword_shift.py` method with resampled intervals, specs as in `asr_compare`). It reproduces the A0 numbers: `ctx` +0.15 (-0.37 to +0.69), `reads` with gold reads +0.73 (+0.16 to +1.31) predicted points on the 386 validation requests.

**GPU check on chmchm1201 (5 Nov, 20:25 GMT+7):** a 1-minute probe kernel (`gpu-probe`, GPU requested) printed no
`nvidia-smi -L` line, so the account still gets no GPU (phone not verified). The module error in its log is expected:
acc3's code dataset is the 02:56 build without `keyword_gain`. B training has not started; it goes to acc2 at its
reset (7 Nov 07:00 GMT+7) unless acc3 is verified first.

**B launched on chmchm1201 (5 Nov, 20:46 GMT+7).** A second probe at 20:44 printed `GPU 0: Tesla T4` and
`GPU 1: Tesla T4`: the account now has GPUs. Code dataset re-versioned (build `2026-11-05 20:45:28`, downloaded back
and diffed against `src/lifemate`: identical). Pushed `b-synth-s1` (`--hours 4.0`, plan `b_synth_s1.json`: folds 0
and 1 + their `b_ctx` passes) and `b-synth-s2` (`--hours 4.5`, plan `b_synth_s2.json`: fold 2 + `b_ctx`, and the
full-data adapter), both with `chmchm1201/lifemate-synth-audio` attached.

## B result: synthetic voices not kept (5 Nov, 23:25 GMT+7)

**Runs.** `b-synth-s1` finished 22:50, `b-synth-s2` 23:20 GMT+7 (chmchm1201, about 5.2 GPU-h in total). No errors.
Training minutes: fold 0 106.8, fold 1 113.6, fold 2 115.5, full 149.0; each `b_ctx` pass about 7.6 min. Synthetic
clips added per training (only clips made from texts of the other folds): fold 0 2,855, fold 1 2,915, fold 2 2,972,
full 4,371. Train/eval clips: fold 0 6,150/1,741, fold 1 6,318/1,633, fold 2 6,346/1,662 (eval sets = exp7's OOF,
5,036 clips). Fold eval WER by epoch (0 = base model): fold 0 38.86 → 8.52, fold 1 38.53 → 10.79, fold 2 41.24 → 8.27;
best = last epoch in all three. Merged OOF: `outputs/b-synth/b/b_train.json`; context passes `outputs/b-synth/b_ctx/`;
adapters `outputs/b-synth/b/fold{0,1,2,full}/best` (configs only; weights stay on Kaggle in the kernel outputs).
Sanity: `b_ctx:none` equals the OOF transcripts exactly (same adapter, same decoding).

**Speech metrics, B against exp7** (`asr_compare`, 95 % intervals by resampling samples):

| slice | WER exp7 → B | change (95 % CI) | names | foreign | numbers | critical_ok |
|---|---|---|---|---|---|---|
| all turns (5,036) | 8.87 → 8.92 | +0.05 (-0.16, +0.27) | 86.0 → 87.2 | 78.0 → 79.5 | 97.4 → 97.2 | 78.1 → 79.4 |
| latest requests (1,545) | 9.21 → 9.26 | +0.05 (-0.25, +0.34) | 88.2 → 89.4 | 74.8 → 76.4 | 98.4 → 97.8 | 73.9 → 75.7 |
| earlier turns (3,491) | 8.55 → 8.62 | +0.07 (-0.22, +0.37) | 84.0 → 85.2 | 81.4 → 82.8 | 96.2 → 96.5 | 81.0 → 82.0 |
| validation 386 | 10.66 → 10.03 | -0.63 (-1.25, +0.03) | 85.4 → 88.9 | 69.2 → 70.9 | 95.2 → 93.5 | 67.6 → 71.0 |

**Decision rule (fixed before training, above): B is not positive.** Latest-request WER did not fall (+0.05, interval
includes 0), and `critical_ok` rose 1.8 points, short of 2. The gains in names (+1.2) and foreign words (+1.6) are the
size of run-to-run noise measured earlier (two trainings of the same recipe: names +1.4, `critical_ok` +1.2). The
validation 386 slice looks better (-0.63) but is a subset of the same comparison and its interval touches 0.

**Predicted agent-score change** (`keyword_gain`, gate for an end-to-end test = +1.0):

| transcripts | right / other wrong / key wrong (of 386) | predicted change (95 % CI) |
|---|---|---|
| exp7 (baseline) | 74 / 188 / 124 | 0 |
| B | 78 / 198 / 110 | +0.45 (-0.29, +1.15) |
| B + context, `ctx` | 85 / 188 / 113 | +0.74 (-0.07, +1.54) |
| B + context, `reads+ctx` | 85 / 193 / 108 | +0.83 (+0.04, +1.62) |
| A0 (exp7 + context), `reads+ctx`, for reference | 85 / 187 / 114 | +0.73 (+0.16, +1.31) |

All below +1.0, so no end-to-end LLM run is spent (rule set before the result).

**Combination C.** Not triggered by the plan (it needed both A and B positive; A0 was positive on speech but not kept
end-to-end, B is not positive). It was measured anyway at no cost by the `b_ctx` passes: B + context `reads+ctx` against
exp7 on latest requests: WER 9.21 → 8.81 (-0.40, -0.71 to -0.09), names 92.0, foreign 83.1, `critical_ok` 80.9. Against
context alone (A0 `reads+ctx`): latest-request WER 8.70 → 8.81 (+0.11, -0.19 to +0.42), names 91.6 → 92.0, foreign 81.8 →
83.1. The synthetic voices add nothing measurable on top of context decoding, and context decoding alone already
failed the end-to-end test (A0 end-to-end result, above).

**Conclusion.** Neither method, nor their combination, gives a gain the agent score can show. The submission keeps the
exp7 speech model with plain decoding. Why B did little: the synthetic clips are clean TTS speech from one model,
while the errors that matter are rare names and English words spoken by real people on phones; the fold filter kept
96.8 % of clips, i.e. the clips were easy for the model already. Hours used: chmchm1201 about 5.3 GPU-h of 30
(rest expires 7 Nov 07:00 GMT+7, unspent).

## The three speech models make different mistakes: combining them (5 Nov 2026, 23:50 GMT+7, analysis only)

The user's request (5 Nov): the ASR attempts above gave nothing; find ways to improve ASR further from the current data.
No GPU used, nothing launched or downloaded. Scripts `asr_three.py`, `asr_keys.py` and the vote transcripts
`rover3_train.json` are in the session scratchpad.

**Data.** Three out-of-fold readings of all 5,036 train clips already exist: `exp7` (5 epochs), `medium10` (10 epochs,
Wave 1) and B (5 epochs over real + synthetic clips). All are PhoWhisper-medium + LoRA r32, alpha 64, on the same
modules (q/k/v/out/fc1/fc2), the same folds (seed 2026), and all three all-data adapters exist too (`exp7`
`asr_medium/full`, `w1-asr` `asr_m10/full`, B `b/full`).

**They disagree a lot.** Normalised transcripts differ on 48.3-48.9 % of train clips for every pair, and on
53.0-54.0 % of the 1,933 public clips. Only 83 of the 1,095 latest requests that `exp7` gets wrong come out with the
identical wrong text from all three; most of those are spelling variants (dùm/giùm, nha/nhé, nghen/nghe,
hông/không), dropped fillers (ạ, của, đi) and short-form numbers ("chín lăm" for 95). Word level: of `exp7`'s wrong
key words (argument words, numbers, time words), 53 % are also wrong in both other readings, 47 % are right in at
least one.

**Combining the three texts (normalised WER %):**

| Slice | `exp7` | `medium10` | B | closest-to-others of 3 | word vote of 3 | best of 3 per clip (oracle) |
|---|---|---|---|---|---|---|
| All turns (5,036) | 8.87 | 8.71 | 8.92 | 7.73 | **7.60** | 5.93 |
| Latest requests (1,545) | 9.21 | 9.26 | 9.26 | 8.10 | **7.90** | 6.40 |
| Earlier turns (3,491) | 8.55 | 8.20 | 8.62 | 7.39 | **7.32** | 5.49 |
| Latest, validation 386 | 10.66 | 10.37 | 10.03 | 9.36 | **9.05** | 7.39 |

Word vote: pivot `exp7`, the other two aligned to it, majority per word slot, ties to `exp7`, built on lower-case
word tokens. `asr_compare` against `exp7` (1,000 draws): all turns -1.27 (-1.39 to -1.13); latest requests -1.31
(-1.50 to -1.14), names 88.2 → 90.7, English words 74.8 → 77.5, numbers 98.4 → 98.4, `critical_ok` 73.9 → 77.3,
exact 29.1 → 33.1 % (89 fixed, 27 broken); earlier turns -1.23 (-1.38 to -1.06); validation latest -1.61
(-2.01 to -1.24), random half -1.61, held-out apps -1.61, `critical_ok` 67.6 → 72.2. This is about 2.5 times the
best single change so far (A0 `reads`, -0.51 on latest requests) and it improves every slice and every turn type.
`keyword_gain`: right / other / key 74 / 188 / 124 → 85 / 192 / 109, **predicted +0.82 (+0.38 to +1.27)**
(B alone +0.45, B + context `reads+ctx` +0.83, A0 `reads+ctx` +0.73).

**The key-word measure counts number formatting as errors.** `keyword_gain` and the 5 Nov regression compare words
without spelling digits out, so "5" against "năm" is a wrong key word. The most common "key" substitutions of
`exp7` are exactly these (5 → năm 11, hai → 2 11, 4 → bốn 10, năm → 5 9, ...). With numbers spelled out on both
sides (`asr_eval.normal_tokens`), 23 of the 124 validation "key" requests are formatting only. `soup_eval` scores
by corrected group: exact 84.9 (83 requests), formatting only 78.9 (23), only other words wrong 67.0 (201), a real
key word wrong 46.3 (102). So the agent copes with number formats; the real key errors are a long tail of
similar-sounding words: tối/tới, trưa/chưa, nay/mai, giờ/dời, trần/trên, họp/học, mở/bỏ, vàng miếng/vòng biếng.
Validation requests with a real key error, by kind: argument words 64, time words 35, numbers 23. With the vote:
102 → 87.

**Reading.** About half of the remaining hearing errors are particular to one training run, so combining runs
removes them, while retraining one model (`medium10`, B) only swaps one set of particular errors for another. The
vote itself cannot ship: three readers plus the LLM come to 6.50B (limit 6B).

### Proposal (written before any run; needs the user's go-ahead): one averaged speech model

- **What:** average the three LoRA deltas (`export_models.merge_mean`, PEFT "cat", as the LLM soup) into one
  PhoWhisper-medium. Same size (0.76B), same speed, no change to the pipeline or to the LLM's training.
- **Test:** for each fold k, the average of the `exp7`, `medium10` and B fold-k adapters (all three never saw fold k)
  decodes its held-out clips, plain greedy decoding, on acc3 (about 0.5 GPU-h; its hours expire unused on
  7 Nov 07:00 GMT+7). Inputs: B's fold adapters are acc3 kernel outputs; `exp7`'s are on this machine;
  `medium10`'s are downloaded from `tranbadat/lifemate-w1-asr` (3 × 133 MB). Both are uploaded to acc3.
- **Code:** `asr.Whisper` and `asr_ctx_eval --adapter` take several adapters joined by `+` (averaged), and
  `export_models --asr-adapter` the same (a `,` still means two separate readings). Checked on CPU first with the
  local `exp7` fold adapters (the average of an adapter with itself must decode exactly like the adapter alone).
- **Rule for the speech test (B's rule, unchanged):** positive if latest-request WER falls with its interval
  entirely below 0, or `critical_ok` on latest requests rises by at least 2 points while latest-request WER does not
  rise; earlier turns may not rise by more than 0.3 points. Also reported: the share of the vote's gain the average
  keeps, (`exp7` − average) / (`exp7` − vote), on all turns.
- **If positive: one validation run of the agent** (soup LLM, the 386 samples, transcripts of the averaged fold
  models, `soup_eval`'s settings) on acc2 after the 7 Nov reset. The expected gain (about +1) is below what 386
  samples can show (about ±2.2), so this run guards against harm rather than proving the gain: **the averaged model
  is kept unless the validation score falls more than 1 point below `soup_eval` (65.34)**. The package then exports
  the average of the three all-data adapters (B's `full` copied from acc3 to main).
- **If the average keeps less than half of the vote's gain:** decode with two models at once, averaging their
  next-word probabilities at every step (`exp7` + `medium10` full: 4.21 + 2 × 0.76 = 5.73B; about +0.3 s per sample on
  an A30). Decided after the first result, with the same rules.
- **Ranked lower:** beam search (a new decoder for the short-context path, likely -0.1 to -0.3), number-format
  clean-up (formatting-only requests already score 78.9 against 84.9, at most about +0.3), PhoWhisper-large
  (-0.7 on one fold, and 5.75B or 6.20B depending on how the organisers count), more data or epochs (`medium10`,
  B: nothing).

### Run record: averaged speech model on out-of-fold clips (6 Nov 2026)

The user's go-ahead (6 Nov, about 00:00 GMT+7): "go ahead and do it".

- **Code** (49 tests pass, 2 new in `tests/test_asr_average.py`): `asr.merge_adapters` merges one adapter, or the
  mean of several deltas through `export_models.merge_mean`; `asr.Whisper` and `asr_ctx_eval --adapter` take
  adapters joined by `+`; `asr_ctx_eval --plain-only` runs only the plain pass; `export_models --asr-adapter a+b+c`
  saves one averaged reading (`,` still separates two readings). The test uses alpha / r = 2, as the real adapters do,
  so a wrong scaling in the average would fail it (the LLM test uses alpha / r = 1).
- **Full-size check on CPU** (`real_avg_check.py`, scratchpad): a random-weight PhoWhisper-medium from the real
  config (763,857,920 parameters) with the real `exp7` fold 0 and fold 1 adapter files. On sampled tensors of both
  encoder and decoder (self and cross attention, fc1, fc2): average of fold 0 and fold 1 against the mean of the two
  singly merged models, max difference 7.5e-09; fold 0 averaged with itself against fold 0 alone, 7.5e-09; layer
  norms and convolutions untouched; no missing or unexpected adapter keys.
- **Transfers:** `medium10` fold adapters downloaded from `tranbadat/lifemate-w1-asr` (3 × 138.5 MB); with the local
  `exp7` fold adapters (adapter, config, processor and tokenizer files only) uploaded as the private dataset
  `chmchm1201/lifemate-asr-avg` (30 files, listing checked). B's fold adapters come from the kernel outputs
  `chmchm1201/lifemate-b-synth-s1` (folds 0, 1) and `-s2` (fold 2). `chmchm1201/lifemate-code` re-versioned
  (build `2026-11-06 00:08:51`), downloaded back and diffed against `src/lifemate`: identical.
- **Adapter lookup** simulated on a fake `/kaggle/input` with the same layout: each fold k gets `asr_medium/foldk`,
  `asr_m10/foldk` and `b/foldk`, all trained without fold k.
- **Run:** `chmchm1201/lifemate-asr-avg-oof` version 1, pushed 00:17 GMT+7 (the name `asr-avg` was refused with
  "409 Conflict", most likely because the dataset has that slug; nothing was created). Quota before: 4.52 h used,
  25.48 h left until 7 Nov 07:00 GMT+7. Plan `scripts/plans/asr_avg.json`: GPU0 folds 0 and 2, GPU1 fold 1, each
  averaged from the three fold adapters, plain greedy decoding, batch 16 (`{out}/avg/fold{k}_none.json`); then GPU1
  decodes fold 1 with the `exp7` fold 1 adapter averaged with itself (`{out}/same`), a check on real weights in
  float16 that should reproduce `exp7`'s fold 1 text on nearly every clip. Command:
  `python scripts/kg.py --account acc3 push --hours 1.0 --dataset chmchm1201/lifemate-asr-avg --from-kernel chmchm1201/lifemate-b-synth-s1 --from-kernel chmchm1201/lifemate-b-synth-s2 asr-avg-oof jobs -- --plan "$(tr -d '\n' < scripts/plans/asr_avg.json)" --deadline-hours 0.8`
- **Scoring after it:** `asr_compare` and `keyword_gain` against `exp7` (the rule written above), plus
  `avg_result.py` (scratchpad): WER of every reading on the same clips and the share of the vote's gain the average
  keeps.

### Result: the averaged speech model is positive (6 Nov 2026, 00:45 GMT+7)

`chmchm1201/lifemate-asr-avg-oof` complete at 00:29 GMT+7 after about 11 min (GPU0 10.5 min for folds 0 and 2,
GPU1 5.8 min for fold 1 then 2.9 min for the check), two Tesla T4, every step exit 0; about 0.2 GPU-h. The log shows
each fold averaging its three intended adapters (`asr_medium/foldk`, `asr_m10/foldk`, `b/foldk` from
`b-synth-s1`/`-s2`). Collected (JSON and log) to `outputs/asr-avg-oof/`; merged `avg_train.json` (5,036 clips, the
same keys as `exp7`'s `medium_train.json`). Rows: `outputs/asr-avg-oof/compare/avg_vs_exp7.json`.

**Check on real weights:** the `exp7` fold 1 adapter averaged with itself reproduces `exp7`'s fold 1 text on 1,624
of 1,633 clips (99.45 %); the other 9 differ by float16 rounding of the merge.

| Slice (turns) | `exp7` | `medium10` | B | word vote of 3 | **average of 3** | Change vs `exp7` (95 %) |
|---|---|---|---|---|---|---|
| All turns (5,036) | 8.87 | 8.71 | 8.92 | 7.60 | **7.23** | -1.64 (-1.81 to -1.47) |
| Latest requests (1,545) | 9.21 | 9.26 | 9.26 | 7.90 | **7.63** | -1.58 (-1.83 to -1.33) |
| Earlier turns (3,491) | 8.55 | 8.20 | 8.62 | 7.32 | **6.85** | -1.70 (-1.92 to -1.46) |
| Latest, validation 386 | 10.66 | 10.37 | 10.03 | 9.05 | **8.75** | -1.91 (-2.47 to -1.37) |
| Latest, random half (202) | 10.71 | | | | 9.06 | -1.65 (-2.43 to -0.87) |
| Latest, held-out apps (184) | 10.60 | | | | 8.41 | -2.19 (-2.91 to -1.49) |

- The average keeps more than the whole gain of the vote (121 % on latest requests, 129 % on all turns): averaging
  the weights beats voting on the texts.
- Latest requests: names 88.2 → 91.1, English words 74.8 → 78.8, numbers 98.4 → 97.5, `critical_ok` 73.9 → **77.6**,
  exact 29.1 → 34.8 % (126 fixed, 39 broken). Earlier turns: names 84.0 → 88.1, English 81.4 → 84.8, numbers
  96.2 → 98.3, `critical_ok` 81.0 → 85.1. All turns: numbers 97.4 → 97.9, exact 47.0 → 52.2 % (387 fixed, 124 broken).
- The numbers dip on latest requests is 4 numbers lost and 1 gained out of 319 (`train_0224` and `train_0279` "131
  triệu" heard as 151 and 171, `train_0767` "RV221" as "RV21", `train_0769` "73" as "bảy trăm ba"); earlier turns
  gained 6 of 289. No new failure kind: clips under 70 % of the reference's words 3 → 2, over 150 % 3 → 3.
- `keyword_gain`: right / other / key 74 / 188 / 124 → 94 / 188 / 104, **predicted +1.35 (+0.72 to +1.99)**, the
  first ASR change above the +1.0 gate for an end-to-end run.

**Decision (rule fixed before the run): positive.** Latest-request WER falls with its interval entirely below 0,
`critical_ok` rises 3.7 points (rule: 2), earlier turns improve. Next, as planned: the agent's validation run with
these transcripts (`scripts/plans/avg_e2e.json`: soup LLM, `soup_eval`'s settings, the 386 samples split over both
GPUs). acc2 has 0.36 GPU-h left, so it runs after acc2's reset (7 Nov 07:00 GMT+7); the averaged model is kept
unless that run falls more than 1 point below `soup_eval` (65.34). Samples whose transcripts are all unchanged must
come out identical to `soup_eval` (drift check). Running it sooner on chmchm1201 would need the two LLM adapters
(about 61M parameters each, roughly 0.5 GB together in float32) copied through this machine.

**Ready for the agent's validation run (6 Nov, 01:00 GMT+7).** `avg_train.json` uploaded as the private dataset
`dangvudinh/lifemate-avg-transcripts` (a "429 Too Many Requests" during creation made `kg.py` report an error, but the
dataset is ready; the file downloaded back has the same sha256, `d74e1f83...144984`). Launch at or after 7 Nov 07:00
GMT+7, once acc2's quota has reset, with the current code uploaded to acc2 first (`kg.py --account acc2 code`, then
download and diff):
`python scripts/kg.py --account acc2 push --hours 1.5 --dataset dangvudinh/lifemate-avg-transcripts --from-kernel dangvudinh/lifemate-w2-e1e2 --from-kernel dangvudinh/lifemate-w3-soup avg-e2e jobs -- --plan "$(tr -d '\n' < scripts/plans/avg_e2e.json)" --deadline-hours 1.3`
Then `python scripts/compare_runs.py outputs/avg-e2e/avg_eval outputs/w3-soup/soup_eval`. If kept, the package
exports `--asr-adapter` as the average of the three all-data adapters (`exp7` `asr_medium/full/best`, `medium10`
`asr_m10/full/best`, B `b/full/best`; B's copied from acc3 to main first).

## Harm check and two more speech copies, all on chmchm1201 (6 Nov 2026, 00:55 GMT+7)

The user asked for the agent's validation run (harm check), two more copies of the speech model and a test of the
average of all five, all on chmchm1201, side by side where the two-session limit allows.

**Uploads.**
- `chmchm1201/lifemate-soup-llm` (private, ready): `e1/adapter` from `dangvudinh/lifemate-w2-e1e2` and `e1s2/adapter`
  from `dangvudinh/lifemate-w3-soup`, the two folders `soup_eval` loaded (its log:
  `/kaggle/input/notebooks/dangvudinh/lifemate-w2-e1e2/e1/adapter` and `/kaggle/working/e1s2/adapter`).
  `adapter_model.safetensors` sha256 `7ad4c86d...8eae95` and `b42ca207...4f71ae`, 243,848,336 bytes each; plus
  `avg_train.json` (608,804 bytes). File listing checked.
- `chmchm1201/lifemate-code` re-versioned (build `2026-11-06 00:52:30`), downloaded back and diffed against
  `src/lifemate`: identical.

**Code.** `asr_train --fold-seed` (default: `--seed`). The fold split stays on seed 2026 (exp7's folds, so every copy
is scored on the same 5,036 out-of-fold clips) while `--seed` changes the batch order and the 400 clips that pick the
best epoch. Test `tests/test_asr_train_folds.py`; suite 50 passed (with `LIFEMATE_DATA` set; without it `test_scorer`
cannot find the data).

**How different the existing copies are (CPU check, before the runs).** Cosine between the actual weight changes
(B·A of each LoRA matrix) on fold 0: `exp7` against `medium10` mean 0.047 over 384 matrices (max 0.33); `exp7` fold 0
against fold 1, 0.030. The A factors are unrelated too (cosine about 0.00), so the LoRA starting point already differs
from run to run (no torch seed is set); none is added. The changes are nearly orthogonal: the average keeps their
small shared part at full size and shrinks each copy's own part to 1/3. Five copies shrink it to 1/5; whether that
helps further is what the test measures. (Scripts: `lora_init_check.py`, `delta_cos.py` in the session scratchpad.)

**Runs (pushed 00:55 GMT+7).**
- `chmchm1201/lifemate-harm-check` (`--hours 1.5`, `--deadline-hours 1.3`), plan `avg_e2e.json`: the soup LLM
  (`e1` + `e1s2`) with `soup_eval`'s settings (`--budget-s 60 --denoise`, the 386 validation samples), transcripts
  `avg_train.json`, two shards over both GPUs.
- `chmchm1201/lifemate-asr-s2027` (`--hours 3.5`, `--deadline-hours 3.3`), plan `asr_s2027.json`: exp7's recipe
  (PhoWhisper-medium, LoRA r32, 5 epochs; `--max-hours 3.2` does not bind) with `--seed 2027 --fold-seed 2026`.
  GPU0 trains folds 0 then 1, GPU1 fold 2 then the all-data model. About 2.6 h expected (exp7: 58 min per fold; the
  all-data model has 1.5 times the clips).
- `asr-s2028`, the same with seed 2028 (`asr_s2028.json`), goes out when the harm check ends.
- Then the five-copy test: `asr_avg.json` with five adapters, attaching `chmchm1201/lifemate-asr-avg`,
  `chmchm1201/lifemate-b-synth-s1`, `-s2`, `chmchm1201/lifemate-asr-s2027` and `-s2028` (about 20 min; the
  three-copy run decoded in 10.5 min).

**Rules, fixed before any result.**
1. Harm check. Samples whose every heard turn has the same text in `avg_train.json` and `medium_train.json` must come
   out identical to `soup_eval`; otherwise inference has drifted, and a control run with the exp7 transcripts in the
   same build comes first. The averaged speech model is kept unless the score falls below 64.34 (more than 1 point
   under 65.34).
2. Each new copy alone. Its own out-of-fold WER (`oof_{fold}.json`) must sit within run-to-run noise of exp7 (8.87;
   `medium10`, a rerun of the same data, landed 0.16 away). A copy above 9.5 is left out of the average.
3. Five against three. The five-copy average replaces the three-copy one if its latest-request WER against the
   three-copy average has a 95 % interval entirely below 0 and `critical_ok` does not fall. Otherwise three stay
   (same size and speed either way, but fewer files to carry). If five is used, the harm check runs again on the
   five-copy transcripts under rule 1.

## Harm check result: averaged speech model kept, no measurable end-to-end change (6 Nov 2026, 01:45 GMT+7)

`chmchm1201/lifemate-harm-check` finished 01:30 GMT+7 (both shards exit 0, 33.5 and 33.7 min; adapters loaded from
`chmchm1201/lifemate-soup-llm`; outputs in `outputs/harm-check/avg_eval/`). Compared with `soup_eval` by
`scripts/compare_runs.py` and the scratchpad scripts `harm_check.py` (drift) and `harm_crosstab.py`.

- **Drift check passed:** the 67 samples whose every heard turn is unchanged are identical to `soup_eval` (turns,
  calls and score). Inference did not drift between the 4 Nov acc2 build and this one.
- **Score 65.24 against 65.34: -0.10 (95 % interval -2.82 to +2.62).** 50 of the 319 samples with changed transcripts
  moved: 25 better, 25 worse. Random half +1.28 (-2.12 to +4.78), held-out apps -1.62 (-5.94 to +2.61). Buckets:
  A -1.38, B +2.65, C -1.60, all inside noise.
- Time: mean 8.74 s (soup 8.43), p95 14.67 s; one sample over 30 s (`train_0790`, 37.5 s, 12 steps to the step cap,
  scored 0 in both runs; the package's own deadline would stop it earlier).
- **Decision (rule fixed before the run): kept.** The score stays above 64.34.
- **Why the predicted +1.35 did not appear.** Of the 46 validation requests whose key words the average fixed
  (`keyword_gain` group better), 41 kept the same score, 3 rose and 2 fell. The 208 requests whose text changed
  without changing group gave 21 wins and 20 losses, the usual flips. `keyword_gain`'s per-sample effects (key word
  wrong -26.1 points) come from a regression across samples, and samples with misheard key words are also harder for
  other reasons, so fixing the word alone moves the score far less. The perfect-transcript run (+17 points) shows
  hearing matters in total; an 18 % cut in word errors can still be worth a point or two, but the 386-sample run
  cannot see under about +-2.7 points.
- What this means for the five-copy test: it can only be judged by its out-of-fold word errors (rule 3); the second
  harm check, if five wins, is a no-harm and drift check, not a gain measurement.

**Copy 1 (`asr-s2027`) finished 03:36 GMT+7.** All four trainings exit 0: fold 0 63.4 min, fold 1 63.6, fold 2 68.9,
all-data 89.3. Held-out sizes 1,741 / 1,633 / 1,662, the same as exp7's folds. Best epoch on the 400-clip check: fold
0 epoch 4 (9.33), fold 1 epoch 4 (9.37), fold 2 epoch 5 (8.44). Out-of-fold transcripts merged to
`outputs/asr-s2027/s2027_train.json`. Against exp7 (`asr_compare`, 2,000 rounds): all turns 8.87 → 9.11 (+0.24,
+0.04 to +0.47), latest 9.21 → 9.45 (+0.24, -0.07 to +0.57), validation latest +0.09, `critical_ok` 73.9 → 74.5.
Rule 2: 9.11 is under 9.5, so the copy goes into the average.

**Copy 2 (`asr-s2028`) finished 04:08 GMT+7.** All four trainings exit 0: fold 0 60.9 min, fold 1 61.3, fold 2 68.2,
all-data 88.0; same held-out sizes as exp7. Best epoch: 5 in all three folds (9.46, 9.39, 8.80 on the 400-clip
check). Merged to `outputs/asr-s2028/s2028_train.json`. Against exp7: all turns 8.87 → 8.89 (+0.02, -0.18 to +0.23),
latest 9.21 → 9.45 (+0.24, -0.04 to +0.55), `critical_ok` all turns 78.1 → 79.2. Rule 2: under 9.5, so it goes in.

**Five-copy test pushed 04:09 GMT+7:** `chmchm1201/lifemate-asr-avg5`, plan `asr_avg5.json` (exp7 + medium10 + B +
copy 1 + copy 2 per fold, `--plain-only`), inputs `chmchm1201/lifemate-asr-avg`, `-b-synth-s1`, `-b-synth-s2`,
`-asr-s2027`, `-asr-s2028`. If five wins by rule 3, the harm check reruns with `avg5_e2e.json` (transcripts
`avg5_train.json` in a new small dataset, LLM adapters from `chmchm1201/lifemate-soup-llm`).

## Five-copy result: five replaces three, by a hair (6 Nov 2026, 04:25 GMT+7)

`chmchm1201/lifemate-asr-avg5` finished 04:20 GMT+7 (exit 0; 9.5 and 5.4 min). The log lists all 15 adapters as
planned (exp7 and medium10 from `lifemate-asr-avg`, B from `b-synth-s1`/`-s2`, copies 1 and 2 from their kernels).
Merged to `outputs/asr-avg5/avg5_train.json` (5,036 clips; 1,172 differ from the three-copy text; sha256
`e747cb6bbedbbf33...`).

| Turns | exp7 | three copies | five copies | five - three (95 % interval) |
|---|---|---|---|---|
| All (5,036) | 8.87 | 7.23 | 7.18 | -0.05 (-0.15 to +0.06) |
| Latest requests (1,545) | 9.21 | 7.63 | 7.48 | -0.15 (-0.30 to -0.003) |
| Earlier turns (3,491) | 8.55 | 6.85 | 6.91 | +0.06 (-0.09 to +0.19) |
| Latest, validation 386 | 10.66 | 8.75 | 8.53 | -0.22 (-0.54 to +0.09) |

- Latest requests, five against three: `critical_ok` 77.6 → 78.1, names 91.1 → 91.4, English words 78.8 → 78.6,
  numbers 97.5 → 98.1, exact 34.8 → 35.3 %. Five against exp7: `critical_ok` 73.9 → 78.1.
- `keyword_gain` on the 386 validation requests: five against three -0.12 (-0.59 to +0.33); five against exp7 +1.23
  (+0.64 to +1.86; three had +1.35).
- **Decision (rule 3, fixed before the run): five replaces three.** The latest-request interval lies entirely below 0
  (upper end -0.003, unrounded from `asr_compare`'s default 2,000 rounds) and `critical_ok` does not fall. The margin
  is the smallest the rule allows: the step from three to five is small, as expected once each copy's own part is
  already shrunk to a third. Same size and speed; only two more all-data adapters to carry into the export.
- Second harm check pushed 04:22 GMT+7: `chmchm1201/lifemate-harm-check5`, plan `avg5_e2e.json`, inputs
  `chmchm1201/lifemate-soup-llm` and `chmchm1201/lifemate-avg5-transcripts` (new, ready). Rule 1 applies: samples
  with all heard turns unchanged against exp7 must match `soup_eval`, and five is kept unless the score falls below
  64.34; if it fails, three stays.

## Second harm check: five copies kept, 66.71 (6 Nov 2026, 05:05 GMT+7)

`chmchm1201/lifemate-harm-check5` finished 04:59 GMT+7 (both shards exit 0, 34.2 and 35.0 min; LLM adapters from
`lifemate-soup-llm`, transcripts `auto:avg5_train.json`). Outputs `outputs/harm-check5/avg5_eval/`.

- **Drift checks passed twice:** the 64 samples whose heard turns equal exp7's are identical to `soup_eval`, and the
  153 samples whose heard turns equal the three-copy text are identical to the three-copy run.
- **Score 66.71.** Against `soup_eval` (65.34): +1.37 (95 % interval -1.43 to +4.22), 29 better / 19 worse; random
  half +1.23, held-out apps +1.53; buckets A -1.38, B +2.24, C +1.56. Against the three-copy run (65.24): +1.48 (-0.40
  to +3.38), 18 better / 8 worse.
- **Decision (rule 1): kept.** The final speech model is the average of the five copies.
- Reading both checks together: -0.10 (three copies) and +1.37 (five copies), each inside the run's noise. The two
  transcript sets differ little (WER 7.23 against 7.18), so most of the gap between the two runs is the usual flips of
  the agent on any text change. The speech change does not hurt the agent and probably helps a little; the 386-sample
  run cannot say how much. What is certain is the hearing: WER 8.87 → 7.18, latest requests with every key term
  right 73.9 → 78.1 %.
- **Time:** mean 9.59 s (soup 8.43, three copies 8.74), p95 16.0 s. This is the machine: on the 232 samples with
  identical outputs, this session took 10 % longer than the three-copy session (median ratio 1.099), and steps (2.32)
  and generated tokens (101) per sample are unchanged. `train_0790` reaches the 12-step cap with both averaged
  transcripts (37.5 s and 40.8 s; `soup_eval` stopped after 7 steps at 23.7 s); it scores 0 in all three runs, and the
  package's own deadline cuts it before 30 s.
- chmchm1201 quota after tonight: 11.28 h used, 18.72 h left until the 7 Nov 07:00 GMT+7 reset.

**For the package:** `export_models --asr-adapter` with the five all-data adapters joined by `+`: exp7
`asr_medium/full/best` (`tranbadat/lifemate-exp7`), medium10 `asr_m10/full/best` (`tranbadat/lifemate-w1-asr`), B
`b/full/best` (`chmchm1201/lifemate-b-synth-s2`), `s2027/full/best` and `s2028/full/best`
(`chmchm1201/lifemate-asr-s2027`, `-s2028`). About 140 MB each; the download waits for the user's go-ahead. The LLM
plan is unchanged: both harm checks used the LLM trained on exp7's transcripts, which is the combination they validate.

## Package speech model built; one final LLM copy to measure the speech change on public (6 Nov 2026, 10:40 GMT+7)

**Speech model for the package (user: "yes download it").** The five all-data adapters (exp7 `asr_medium`, medium10
`asr_m10`, B `b`, `s2027`, `s2028`, each `full/best`, 138.5 MB) were downloaded from their kernels. The base
PhoWhisper-medium weights are not on this machine (3 GB), so the averaged model was built from the packaged one, which
is the base plus exp7's merged delta: W_new = W_pkg − Δexp7 + mean(Δ of the five), in float32, saved in float16
(scratchpad `swap_delta.py`, one weight at a time; the first version held all five full-size deltas at once and was
killed by the kernel's out-of-memory guard at 09:44, which also ended the session; nothing had been written).
- Self-check: the same script with exp7 alone gives back the packaged weights exactly (763,857,920 of 763,857,920
  equal; only the tensor order in the file differs).
- 384 of 947 tensors changed (the LoRA targets), largest change 0.042; 763,857,920 parameters, total package 4.97B.
- CPU read check on 40 train clips (`pkg_asr_check.py`): 33 identical to the old model, the others differ by a word or
  two. Train clips were seen by both all-data models, so this only shows the file reads normally.
- Installed as `models/asr` (`outputs/asr-avg5-export/asr`, hard links); `models/sha256.json` rewritten (link to the
  rehearsal copy broken first; only `asr/model.safetensors` changed, now `14e728d4…`). The rehearsal speech model stays
  in `outputs/w3-e2e-dry/models/asr`. **`models/llm` is still the 3 Nov rehearsal LLM (submission 2's), not a final
  model.**
- The five adapters as private datasets: `chmchm1201/lifemate-asr-avg5-full` (the main copy was started, then stopped to free bandwidth; not created)
  (folders `<name>/full/best`, so `auto:<name>/full/best` finds each).

**Run `chmchm1201/lifemate-final1`, pushed 10:42 GMT+7 with `kg.py --account acc3 push --hours 11.5 --dataset chmchm1201/lifemate-asr-exp7 --dataset chmchm1201/lifemate-asr-avg5-full final1 jobs -- --plan "$(tr -d '\n' < scripts/plans/final1_s2027.json)" --deadline-hours 11.2` (user: "choose 1 best seed so far and train only one model that I can test how my
ASR improvement affects the final result").** Plan `scripts/plans/final1_s2027.json`, one session:
- GPU0: one all-data copy of the E1 recipe (`--mask-names 0.3`, exp7 training transcripts as validated) with
  `--seed 2027`, the seed of `e1s2` (64.18 alone against 62.94 for E1's seed). The +1.24 between the two seeds is seed
  noise (interval −2.42 to +4.90), and an all-data run with the same seed is a different run, so this is the best
  seed by name only. Then public with the exp7 transcripts (`public_exp7asr`).
- GPU1: transcribes public with the five-copy speech model (`transcribe --adapter auto:a+auto:b+...`; the module now
  looks up each `auto:` part), waits for the adapter, then public with those transcripts (`public_avg5asr`).
- Same LLM in both files, so the difference between their public scores is the effect of the speech change alone.
- Expected time: training about 8.9 h (E1 recipe 434.7 min for 858 steps, all data about 1,051 steps), public about
  1.5 h (634 samples; 386 took 55 min), about 10.5 h of acc3's 18.72 h. Limit 11.5 h, job deadline 11.2 h.
- **Rule, fixed now:** the five-copy speech model stays in the package unless `public_avg5asr` scores more than 3
  points below `public_exp7asr`. Validation could not resolve the agent effect (+1.37, −1.43 to +4.22 on 386 samples);
  the public file has 634 samples, so a difference under about 2-3 points is noise there too.
- Not tested by this run: four copies averaged (the earlier plan for 7 Nov); that stays open.

## final1 finished: one all-data LLM copy, two speech versions (6 Nov 2026, 22:10 GMT+7)
- Run chmchm1201/lifemate-final1 COMPLETE. Training: 1,028 steps, 1.96 epochs, 576 min, peak 13.0 GB, exit 0. Adapter in `outputs/final1/final1/adapter`.
- gpu1 transcribed public_test with the five averaged speech adapters (all 5 found, 6.7 min) and ran inference: 634/634 samples, 92.9 min, mean 8.75 s, max 35.5 s per sample, 3 over 30 s. Stops: done 550, asked 71, repeat 12, max_steps 1.
- gpu0 inference with the exp7 transcripts was killed by the 12 h session limit (exit -15) at 632/634; missing `public_0695`, `public_0699`. These two rows were copied from the avg5 file to make a complete upload file, so exp7 file is 632 own rows + 2 borrowed (disclosed).
- Of the 632 shared samples 427 are identical and 205 differ between the two speech versions.
- Upload files (both 634 unique ids, keys id/tool_calls/state_hash):
  - `outputs/final1/public_avg5asr/submission.jsonl` (candidate, five-copy speech)
  - `outputs/final1/public_exp7asr/submission.jsonl` (reference, single-copy exp7 speech)
- Rule fixed earlier: five-copy speech stays unless public_avg5asr is more than 3 points below public_exp7asr. Public scores pending the user's upload.
- Lesson: train 578 min + inference 93 min does not fit one 12 h session; next time put the second inference on the other GPU or cut the budget.

## final1 public scores (6 Nov 2026, 22:20 GMT+7)
- Five-copy speech (public_avg5asr): **66.68**. Single-copy exp7 speech (public_exp7asr): **64.08**. Same LLM adapter, same 634 samples; difference +2.60 for the five-copy speech.
- Previous public best 62.70 (submission 3, `full2`); final1 + five-copy is +3.98 over it (LLM recipe E1 + speech change together).
- Rule (fixed before results): keep five-copy speech unless it was >3 points below single-copy. It is 2.6 points ABOVE, so it stays. Not a significance proof (seed noise per sample ~21% flips), but direction matches validation (WER 8.87 -> 7.18, agent 66.71 vs 65.34).

## Deep EDA and research report (7 Nov 2026, 00:05 GMT+7, local CPU only)
- Kaggle Grandmaster plugin adopted in place: `.kaggle-gm/` holds the competition facts, a ledger of 8 runs and the accepted baseline `0008_harm-check5-avg5asr` (66.71). kgkit needs the `kaggle-grandmaster` conda env's python (scipy, scikit-learn); the `lifemate` env lacks scipy.
- Written: `eda.md` (full data study) and `research_report.md` (ranked discoveries and the plan), both in the repo root. Scripts: `scripts/eda/` (`common`, `batch_table`, `batch_detect`, `post_rules`, `lost_points`, `hash_diff`, `errors`, `fuzzy_style`, `punct_rule`, `audio_feats`, `asr_slices`). Only train states were read; nothing under `public_test_environment/`.
- Key facts:
  - Three generator batches. The inputs switch at train ids 425 and about 917, and at public ids 174 and 393. Public mix is 24/32/44 %.
  - A classifier on visible inputs finds the batch: 96 % on train (5-fold), 94 % agreement on public.
  - Batch C is limited by the LLM. Validation scores on word-perfect transcripts are A 92.6, B 88.1, C 62.6.
  - Validation reweighted to the public mix gives 68.15, against 66.68 measured on public.
  - Unseen apps cost points within the same batch: held-out half against random half is −9.8 in B and −4.9 in C.
- Rules measured on `harm-check5` with `post_rules.py`. State-safe batch-habit rules (calendar end, rule title) give +0.35 (3 samples, none down). Contact-name rewrite gives +0.09; batch-A list_events gives +0.00; the asks are already well formed (37/37).
- Recommendation, not started and waiting for the user's go: worked notes before the calls (distilled reasoning, aimed at batch C), on acc2 or acc3 next to the four-copy final. The keep/drop rule and schedule are in `research_report.md` section 3.
- Nothing was launched, uploaded or downloaded.
