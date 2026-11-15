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

## Worked notes: design, written before any training (7 Nov 2026, 15:40 GMT+7)

The user's `/goal`: run the worked-notes experiment of `research_report.md` section 3, end to end, with a before/after
table and, if kept, a ready-to-upload `outputs/<run>/submission.jsonl`. Nothing is uploaded to the leaderboard.

**What a note is.** One short Vietnamese paragraph inside the first think block of the final turn, right after the
restated request (`<think>\n{audio_text}\n{note}\n</think>\n\n<tool_call>...`). Later steps are unchanged. A note may use
only what the model sees before its first call: the time, profile, history (with earlier tool results), and the
request. Its content covers dates and times resolved with the arithmetic, counts, what "đó/ổng/bữa đó" points to, the
first tool by name (with a short reason when not obvious), the missing parameter for an ask, and "không gọi tool" with a
reason for an empty answer.

**Who writes them.** One Sonnet subagent (`model: sonnet`), Read and Write tools only, reading only `notes/GUIDE.md`
and `notes/inputs/batch_NNN_pK.txt`. No external API. The inputs hold the 1,159 non-validation train samples only
(`scripts/notes/make_inputs.py`, shuffled with seed 2026 into 24 batches of 50; the script asserts that no validation id
appears in any input file). Values that only a tool result of the final turn reveals are masked in the gold calls the
writer sees.

**Checker (`scripts/notes/check_notes.py`, written before the first note).** A note passes when it:
- is one line, at most 60 words and 100 Qwen tokens, without `< > { }`;
- belongs to the right batch, and is not a validation sample (the raw file is also searched for every validation id);
- names the first gold tool, and names only installed tools;
- states every *required* gold value: dates D/M, times H:MM, numbers in digits, IDs verbatim, the ask's tool and
  parameters; "không gọi tool" when gold calls nothing;
- states nothing contradictory:
  - every date, time, number and ID in it is gold, visible, a spoken number, or simple arithmetic on those;
  - weekdays match their dates;
  - no 12-hour mix-up against a gold time;
  - no ID that only a result of this turn reveals.

**Sorting gold values (`scripts/notes/notes_common.py`).** A value is *required* when it is knowable at step 1. It is
*optional* (allowed, not required) when it may come from a read of this turn:
- a value a read returns;
- a count, sum or product over read values, or price × a spoken ratio;
- a time relative to a read event, or a time minus a route duration.

It is *hidden* (forbidden) when it is an ID that only a result reveals. The writer flagged 7 values that the first
versions still required (15 l × fuel price, the sum of two SMS amounts, the members of a group minus the user, 16:00 minus
the route time, 2 chỉ × the ring price, the dose time from `medication.list`, and 9:30 − 20 min − route time). The rules
were widened each time, and those notes were rewritten to state the rule rather than the value. The checker also learnt
Vietnamese number words ("hai lăm ngàn rưỡi" = 25500, digit-by-digit phone numbers), e-mail addresses, enum values,
dates from earlier messages, and "hôm qua". A false alarm costs a rewrite. A missed leak would teach the model to guess
read results, so the rules lean towards optional.

**Pass rates so far** (first pass, under the checker version of the time; the final version re-checks every note):
- pilot 19/20;
- batch 000 rest and batch 001: 47/50 and 47/50;
- batches 002 and 003: 49/50 and 49/50.

All failures before the final checker were checker gaps or the 7 leaks above. Under the final checker, all 200 pass;
the 7 leaky notes were rewritten.

**Pilot usage:** 72 k Sonnet tokens for 20 notes (about 3.6 k per sample, 47 s). Notes average 37 Qwen tokens (max
63) and 21 words.

**Code** (tests: `tests/test_notes.py`, suite 53 passed):
- `prompts.encode_conversation(..., note=)` and `prompts.think_lead`;
- `train --notes package|file`: notes from `src/lifemate/notes.jsonl`, built by `scripts/notes/build_package_notes.py`.
  It refuses notes for held-out ids, and masking and app dropping use the same random streams as E1;
- `infer`/`solve --first-tokens N`: the first turn may decode N tokens instead of 256 (the note sits there);
- `train --fla DIR`: a speed option only. It installs flash-linear-attention 0.5.2 into a private folder for the
  training process, so transformers uses FLA's chunked gated-delta-rule kernel. The inference processes and the Docker
  image keep the reference path. It is tested first in `dangvudinh/lifemate-fla-smoke` (21 steps, reference on GPU0 and
  FLA on GPU1; plan `scripts/plans/fla_smoke.json`).

**Training and validation (plans `scripts/plans/notes_folds.json` and `notes_folds_fla.json`).** One acc3 session:
- **Training.** GPU0 trains `n1` (E1 recipe: exp7 transcripts, `--mask-names 0.3`, 2 epochs, `--synth package`,
  `--tool-drop 0.5`, `--label-history`, `--denoise`, plus `--notes package`, seed 2026). GPU1 trains `n2`, the same
  with seed 2027. These are the seeds of `e1` and `e1s2`.
- **Validation.** Each GPU waits for the other's adapter. Then the averaged pair (`--adapter n1,n2`, i.e.
  `merge_mean`, the soup procedure) runs on the 386 samples with the unchanged five-copy transcripts
  (`auto:avg5_train.json`): `--budget-s 60 --denoise --first-tokens 512`, two shards.
- **Timing control.** The baseline pair (`e1`, `e1s2` from `chmchm1201/lifemate-soup-llm`) runs on the first 100
  validation samples in the same session. Its calls must equal `harm-check5`'s (drift check). Its seconds measure that
  session's machine speed.
- The 564 synthetic conversations of `--synth package` keep no note: the user scoped the notes to train samples.

**Keep-or-drop rule (fixed now, before any result; from research_report.md section 3 and the user's goal).** Keep the
notes only if all of these hold, against `outputs/harm-check5/avg5_eval` (66.71):
1. the validation mean is above 66.71;
2. the random half is not worse (difference ≥ 0);
3. the held-out-app half is not worse (difference ≥ 0);
4. batch C (ids 919+) is up;
5. the slowest sample is under 30 s at A30 speed (T4 seconds / 2);
6. the mean seconds per sample rises by at most 50 %, raw means against harm-check5's 9.59 s, as earlier runs were
   compared. The machine-adjusted ratio from the control is reported, not used.

`scripts/notes/compare_notes.py` applies the rule and prints the paired 95 % intervals (overall, A/B/C, both halves,
reweighted 24/32/44). Training loss is reported as in-sample only.
- **If dropped:** stop and report. The four-copy final stays the plan.
- **If kept:** two all-data copies with notes, at 1.15× epochs (2.3), averaged. Then public test with the five-copy
  transcripts, checked against the `final1` submission format.

### Progress: batches 004-010, checker update, speed test (7 Nov 2026, 16:50 GMT+7)

**Notes.** 550 of 1,159 notes are saved (`notes/batch_000.jsonl` … `batch_010.jsonl`), and all pass the current checker.
First-pass rates under the checker of the time:
- batches 004, 005 and 006: 47, 49 and 48 of 50;
- batches 007 to 010: 193 of 200.

The 7 failures in 007 to 010 were all checker gaps: the notes were correct, so the checker was fixed, not the notes.
- `note_numbers` reads scaled money ("35,2 triệu" = 35200000).
- "rưỡi" allows x.5 values and their products ("tiếng rưỡi" × 15000 = 22500; "triệu rưỡi" = 1500000).
- An e-mail address that gold sends is a value, not an ID.
- Enum values of a tool schema (car4) are never hidden IDs.
- A time may differ by a duration shown or said earlier (8:30 + 42 phút) from an exact time, but not from the
  5-minute grid of an hour.

**Classifier (causality), now more cautious.** When any call comes earlier in the final turn, a value in a later call
that the latest request does not say outright is optional. This holds even if an older turn shows it, since a match
can be chance: train_0381's alarm 9:00 came from the football event read in this turn, while 9:00 also appeared in an
older reminder. Only a time said in the latest request stays required, as a time; its date may come from the read
(train_0952: "chín giờ sáng" with dates from voucher expiries). History results in the writer's inputs are now cut at
1800 characters instead of 900. The inputs were rebuilt, and the ids and order are unchanged (checked with `cmp`
against the first `order.json`).

**Leak review by hand.** `optional_report.py` now lists only optional values that a note states and that neither the
request nor the history shows. For batches 000 to 010 it lists 26 notes. I checked each against the visible text, and
all 26 are worked out from the request or an earlier turn ("bảy rưỡi sáng = 7:30", "họp 19:30 (lượt trước) trừ 2 tiếng
= 17:30", "ba trăm = 300000", "15:00 − 13:35 = 85"). None states a value that only a read of this turn gives.

**Speed test (`dangvudinh/lifemate-fla-smoke`, 21 steps, same seed, one T4 each):**

| | reference (GPU0) | FLA 0.5.2 (GPU1) |
|---|---|---|
| step 1 loss | 0.5339 | 0.5341 |
| step 1 elapsed | 0.5 min | 5.4 min (Triton compile) |
| steps 1 to 20 | 10.1 min (0.53 min/step) | 10.9 min (0.57 min/step) |
| step 20 loss | 0.4106 | 0.4197 |
| total | 11.1 min | 16.8 min |

FLA's kernel was used (the log says so), but on the T4 it is about 8 % slower per step and adds about 5 minutes of
compiling. A LoRA step on a 4B model is bound by the dense matmuls: about 6 × 4e9 × 3k tokens ≈ 70 TFLOP per sample,
about 8 s on a T4. So the linear-attention kernel is not the bottleneck. Decision: no `--fla`; the plans without
`_fla` are used. causal_conv1d also falls back to its reference code, but it is a small conv, and a CUDA build has no
offline wheel here; not worth the risk.

**Quota (week reset 7 Nov 07:00 GMT+7):** acc2 29.65 h, acc3 30 h, main 30 h. The fold session runs on acc3.

**Writer:** the first Claude account hit its weekly limit at the start of batch 011, before any file was written. The
user switched accounts, and the same writer resumed (16:48).

### Notes finished; fold session pushed (7 Nov 2026, 17:17 GMT+7)

**All 1,159 notes are in `src/lifemate/notes.jsonl`, and 0 were dropped.** Each one was checked again by
`build_package_notes.py`. Mean 22.8 words and 41.1 Qwen tokens (max 57 words, 93 tokens).
- **First pass** (the writer's first version of each note):
  - under the final checker: 1,154 of 1,159 (99.6 %);
  - under the checker of the time: 193/200 for batches 007-010, 298/300 for 011-016, and 303/309 for 017-023.
- **Rewrites:** 13 notes, through fix files in `notes/parts/*_fix1.jsonl`:
  - 7 values the writer flagged itself as coming from reads (batches 000-002);
  - 2 notes over 100 tokens (train_1511, train_0773; every digit is one token);
  - 1 note writing "7:45 tối" next to 19:45 (train_0178);
  - 2 notes not naming the first gold tool (train_1612, train_1579);
  - 1 leak found by the second scan (train_1634).
- **Checker gaps fixed in this round** (no note changed for them): a link the history shows is a value, not a tool or
  an ID; "chín chục" = 90; a capitalised number word after ":" or "." is a number, not a name.

**Leak review.**
- **Optional report:** 41 notes state a value that may depend on a read and is not shown verbatim. I checked all 41
  against the request and history. Each is worked out from what the user said or an earlier turn ("bảy rưỡi sáng =
  7:30", "hạn 5 giờ chiều 12/10" in an older group chat, "một trăm rưỡi = 150000").
- **Second scan** (`read_leak_scan.py`): it lists numbers and times that a note states, that a *read* of the final turn
  returns, and that the request and history do not show. It listed 9 notes. 8 were fine ("nửa tiếng" = 30, 4 m =
  400 cm, 2 tấn = 2000 kg, 8:30 − 2 tiếng). The ninth, train_1634, was a real leak: "có hai phần thưởng (voucher 100
  nghìn, 50 nghìn)" came from that turn's `loyalty.get_points`. The checker had let 100000 through as 100 × 1000. It
  was rewritten as the rule only. After the rewrite, 6 notes remain on the list, all fine.

**Validation check, independent of the checker.** None of the 386 validation sample ids (`splits.json` random 202 +
apps 184) appears anywhere in `src/lifemate/notes.jsonl` or in any file under `notes/` (inputs, parts, fixes, batch
files). The 6 `held_apps` entries are app names, not sample ids.

**Writer usage:** 8 rounds of the one Sonnet writer, 4.14 M subagent tokens and 27.5 minutes of work in all. The pilot
estimate was 3.6 k tokens per sample, or 4.2 M. The first Claude account hit its weekly limit during this; the user
switched accounts.

**Code:** `chmchm1201/lifemate-code` was uploaded at 17:15 (BUILD "worked notes: 1159 checked notes, --notes,
--first-tokens"), downloaded again and diffed: identical to `src/lifemate`, notes included. Tests: 53 passed.

**Run `chmchm1201/lifemate-notes-folds`**, pushed 17:17 GMT+7:
`kg.py --account acc3 push --hours 11.5 --dataset chmchm1201/lifemate-asr-exp7 --dataset chmchm1201/lifemate-avg5-transcripts --dataset chmchm1201/lifemate-soup-llm notes-folds jobs -- --plan "$(tr -d '\n' < scripts/plans/notes_folds.json)" --deadline-hours 11.2`.
- No FLA.
- Expected time: about 7.6 h of training (858 steps × 0.53 min), then about 45 min of validation on two GPUs and
  8 min of control, so results around 02:00 GMT+7 on 8 Nov.
- The keep-or-drop rule is the one fixed above, applied by `compare_notes.py`.

### All-data step prepared, used only if the notes are kept (7 Nov 2026, 17:22 GMT+7)

These steps were prepared in case the fold result says KEEP. Nothing trains before the decision.
- **Transcripts:** `chmchm1201/lifemate-avg5-public` holds `avg5_public_test.json`, a byte copy of
  `outputs/final1/avg5_asr/public_test.json` (the five-copy public transcripts behind the 66.68 public file). It was
  downloaded again and compared: identical.
- **Two sessions instead of one, to keep the epochs.** The all-data set has 2,102 conversations (1,538 real + 564
  synthetic), so 2.3 epochs (1.15× E1's 2.0) is 1,209 steps, about 11.1 h at final1's 0.55 min/step. That leaves no
  room for public inference in a 12 h session: final1's single-GPU inference took 93 min, and notes add about 30 %. The
  earlier one-session plan would have stopped training at 10.4 h (about 2.14 epochs). So:
  - `scripts/plans/notes_full.json` trains only: `a1` with seed 2026 and `a2` with seed 2027, the E1 recipe plus
    `--notes package`, `--epochs 2.3`, `--max-hours 11.3` (a cap; it binds only above 0.56 min/step). Command:
    `kg.py --account acc3 push --hours 12 --dataset chmchm1201/lifemate-asr-exp7 notes-full jobs -- --plan "$(tr -d '\n' < scripts/plans/notes_full.json)" --deadline-hours 11.8`.
  - `scripts/plans/notes_public.json` then runs the averaged pair on public test with the five-copy transcripts,
    `--denoise --first-tokens 512 --budget-s 60`, on two shards. Command:
    `kg.py --account acc3 push --hours 2.5 --from-kernel chmchm1201/lifemate-notes-full --dataset chmchm1201/lifemate-avg5-public notes-public jobs -- --plan "$(tr -d '\n' < scripts/plans/notes_public.json)" --deadline-hours 2.3`.
- **Check:** `scripts/notes/finalize_public.py <run>/public_notes outputs/notes-full/submission.jsonl` merges the
  shards in public order and checks the final1 format: 634 rows, same id order, keys `id`, `tool_calls`, `state_hash`,
  call shape, a 64-hex hash, and every detail row present. Self-test: rebuilding final1's file from its shard gives a
  byte-identical file.
- The FLA plan variants (`notes_folds_fla.json`, `notes_full_fla.json`) were removed, since FLA is not used.

## Handoff: worked-notes experiment (7 Nov 2026, 17:35 GMT+7)

The user cleared the goal and turned this machine off. The Kaggle run below keeps going on Kaggle's servers. Turning
the machine off stops only the local waiter. This section is the starting point for the next session.

### What was done (7 Nov)

1. **Design first.** The design and the keep-or-drop rule were written before any training, in "Worked notes: design,
   written before any training" above. Sources: research_report.md section 3 (its TEMPORARY section ignored), eda.md,
   CLAUDE.md and this log.
2. **Code** (`tests/test_notes.py` added; suite: 53 passed):
   - `src/lifemate/prompts.py`: the note goes after the restated request in the thinking block of the first step of
     the final turn;
   - `src/lifemate/train.py`: `--notes package|FILE`, which refuses notes for held-out ids, plus `--fla DIR`, a tested
     speed option that is not used;
   - `src/lifemate/infer.py` and `src/lifemate/solve.py`: `--first-tokens N`, the token limit of the first step.
3. **Note tools** in `scripts/notes/`:
   - `notes_common.py`: sorts each gold value as required, optional (may come from a read of the final turn) or
     hidden;
   - `make_inputs.py`: the writer's inputs, validation removed;
   - `check_notes.py`: the checker;
   - `assemble.py`: merges parts and fixes, checks them and saves `notes/batch_NNN.jsonl`;
   - `optional_report.py` and `read_leak_scan.py`: the two leak reviews;
   - `build_package_notes.py`: builds `src/lifemate/notes.jsonl`;
   - `compare_notes.py`: applies the keep-or-drop rule;
   - `finalize_public.py`: merges the public shards and checks the final1 format.

   The writer's instructions are in `notes/GUIDE.md`.
4. **Notes.** One Sonnet writer wrote notes for the 1,159 train samples outside validation. It never saw the 386
   validation samples.
   - All 1,159 pass the checker, and 0 were dropped.
   - 13 were rewritten: too long, first tool not named, a value only a read could give, or a 12-hour time next to its
     24-hour form.
   - 50 flagged notes were checked by hand, and 1 real leak was found and rewritten (train_1634).
   - No validation id appears in any note file or input.
   - The writer used 4.14 M tokens.

   Details are in "Notes finished; fold session pushed" above.
5. **Speed.** The FLA kernels were about 8 % slower on a T4, so they are not used.
6. **Uploads to acc3** (chmchm1201), each downloaded again and compared as identical:
   - `lifemate-code`: the current `src/lifemate`, including `notes.jsonl`;
   - `lifemate-avg5-public`: `avg5_public_test.json`, a copy of `outputs/final1/avg5_asr/public_test.json`.
7. **Run pushed:** `chmchm1201/lifemate-notes-folds` at 17:17 GMT+7, plan `scripts/plans/notes_folds.json`.
   - **GPU0:** `n1`, the E1 recipe plus `--notes package`, seed 2026.
   - **GPU1:** `n2`, the same with seed 2027.
   - **Then:**
     - `notes_eval`: the averaged pair (soup) on the 386 validation samples, with the unchanged five-copy transcripts
       `avg5_train.json`, `--denoise --first-tokens 512 --budget-s 60`, two shards;
     - `control_eval`: the old e1 + e1s2 pair on the first 100 samples, as a timing and drift control.

### Current state (17:35 GMT+7)

- **Running:** `chmchm1201/lifemate-notes-folds` on Kaggle acc3. It should finish around 02:00 GMT+7 on 8 Nov; the
  session's hard limit is 11.5 h, which ends at 04:47. Nothing else is running.
- **No result yet.** No ledger entry has been added. The accepted baseline stays `0008_harm-check5-avg5asr` (66.71 on
  validation), and the public best stays final1 (66.68).
- **Quota:** acc3 had 30 h, and this run uses about 9 h; acc2 has 29.65 h; main has 30 h. The weekly reset is 14 Nov
  07:00 GMT+7.
- **Not committed to git:**
  - modified: `log.md`, `src/lifemate/{infer,prompts,solve,train}.py`;
  - new: `notes/`, `scripts/notes/`, `scripts/plans/{fla_smoke,notes_folds,notes_full,notes_public}.json`,
    `src/lifemate/notes.jsonl`, `tests/test_notes.py`.

  `research_report.md` also has a stray line "/" at its end, added at 16:59 and not by Claude; look at it before
  committing.

### What to do next, in order

Run everything from the repo root.

1. **Status:** `python scripts/kg.py --account acc3 status notes-folds`. If it shows an error, collect it (step 2),
   read the end of `outputs/notes-folds/lifemate-notes-folds.log` and report. If a step fails twice, stop and report.
2. **Collect** (small files only):
   `python scripts/kg.py --account acc3 collect notes-folds --pattern '(\.json$|\.jsonl$|\.log$)'`
3. **Sanity checks:**
   - `outputs/notes-folds/jobs.json`: every step has exit 0.
   - The log shows the BUILD line "worked notes: 1159 checked notes", "worked notes: 1159", and about 1,159 noted out
     of 1,716 conversations for each training run.
   - `n1/metrics.json` and `n2/metrics.json` show about 858 steps (2 epochs). Training loss is in-sample: report it,
     but never use it to decide.
   - `notes_eval` has 386 detail rows, and `control_eval` has 100.
4. **Compare:**
   `python scripts/notes/compare_notes.py outputs/notes-folds/notes_eval outputs/harm-check5/avg5_eval --control outputs/notes-folds/control_eval --out outputs/notes-folds/decision.json`
   - **Control:** "identical calls" should be 100 of 100, which shows nothing else drifted.
   - **Decision:** KEEP only if all six hold: mean above 66.71; random half not worse; held-out-app half not worse;
     batch C up; the slowest sample under 30 s at A30 speed (T4 seconds / 2); the mean time up by at most 50 %, on
     raw means against 9.59 s.
5. **Record:**
   - Ledger:
     `PYTHONPATH=/home/nammovuivui/.claude/plugins/cache/claude-code-kaggle-grandmaster/kaggle-grandmaster/1.20.0 /home/nammovuivui/anaconda3/envs/kaggle-grandmaster/bin/python -m kgkit ledger add notes-folds <overall notes score> --parent 0008_harm-check5-avg5asr --notes "<diff, 95 % interval, decision>"`.
   - Add a log.md entry with the before/after table: overall, batches A, B and C, both halves, reweighted 24/32/44,
     seconds per sample, and paired 95 % intervals.
6. **If DROP:** stop and report to the user. The final stays as planned: final1-style files, public 66.68.
7. **If KEEP** (everything is on acc3; quota is enough):
   1. Train the two all-data copies, 2.3 epochs, about 11.3 h:
      `python scripts/kg.py --account acc3 push --hours 12 --dataset chmchm1201/lifemate-asr-exp7 notes-full jobs -- --plan "$(tr -d '\n' < scripts/plans/notes_full.json)" --deadline-hours 11.8`
   2. When it is complete, run public test, about 1.3 h:
      `python scripts/kg.py --account acc3 push --hours 2.5 --from-kernel chmchm1201/lifemate-notes-full --dataset chmchm1201/lifemate-avg5-public notes-public jobs -- --plan "$(tr -d '\n' < scripts/plans/notes_public.json)" --deadline-hours 2.3`
   3. Collect it: `python scripts/kg.py --account acc3 collect notes-public --pattern '(\.json$|\.jsonl$|\.log$)'`
   4. Merge the shards and check the format:
      `LIFEMATE_DATA=$PWD/train+public_test/train+public_test python scripts/notes/finalize_public.py outputs/notes-public/public_notes outputs/notes-full/submission.jsonl`
      This checks 634 rows in final1's id order, the keys `id`, `tool_calls` and `state_hash`, and every detail row
      present.
   5. Add the ledger entry and a log.md entry. The user uploads `outputs/notes-full/submission.jsonl` by hand at
      challenge.zalo.ai; Claude never uploads.
   6. Later, outside this goal: the Docker package would need the averaged `a1`/`a2` LLM exported into
      `models/llm`. That is a multi-GB download, so ask the user first.

## Worked-notes fold run: result, DROP (8 Nov 2026)

`chmchm1201/lifemate-notes-folds` completed; all four steps per GPU exited 0. n1/n2: 858 steps, 2.0 epochs, 1,159
noted samples, notes in 1,152 of 1,716 conversations. `notes_eval` 386 rows, `control_eval` 100 rows; control:
100/100 identical calls, so nothing else drifted. `compare_notes.py` → `outputs/notes-folds/decision.json`.

| slice | n | notes | 0008 | diff | paired 95 % |
|---|---|---|---|---|---|
| overall | 386 | 66.01 | 66.71 | -0.70 | -4.60..+3.13 |
| batch A | 59 | 87.67 | 79.51 | +8.17 | +0.31..+16.64 |
| batch B | 135 | 73.18 | 72.99 | +0.19 | -5.78..+6.23 |
| batch C | 192 | 54.32 | 58.37 | -4.05 | -9.97..+1.83 |
| random half | 202 | 67.37 | 70.96 | -3.58 | -8.63..+1.46 |
| held-out-app half | 184 | 64.52 | 62.06 | +2.47 | -3.40..+8.36 |
| reweighted 24/32/44 | | 68.36 | 68.12 | +0.24 | |

Time: 11.48 s/sample mean vs 9.59 (raw ×1.20, machine-adjusted ×1.33); max 24.3 s T4 (12.2 s A30 est.).
Rule: mean above 66.71 ✗, random half ✗, held-out-app ✓, batch C up ✗, speed ✓ ✓ → **DROP**. Ledger: notes-folds.
The notes-full / notes-public runs are not pushed. Final stays final1-style (public 66.68, validation 66.71).

## Why the notes helped batch A and hurt batch C (8 Nov 2026, 06:15 GMT+7, local CPU only)

Reproduce: `LIFEMATE_DATA=$PWD/train+public_test/train+public_test python scripts/notes/why_notes.py outputs/notes-folds/notes_eval outputs/harm-check5/avg5_eval`.

**By batch and half** (notes − baseline, samples up/down):

| | random half | held-out-app half |
|---|---|---|
| A | +8.17 (6/1) | — |
| B | −9.31 (2/7) | +5.96 (12/6) |
| C | −7.94 (5/15) | −0.47 (14/12) |

The batch A gain rests on 7 changed samples (6 up, 1 down): two-sided sign test p = 0.125, and the slice was picked
after the results. Seed-to-seed swings in batch A between earlier runs were −3.6 to +2.0.

**By what the answer key does** (the clearest split):

| answer key | n | diff | up/down | A | B | C |
|---|---|---|---|---|---|---|
| acts, no read needed | 95 | **+5.26** | 14/6 | +25.0 | +7.14 | +1.19 |
| acts after reads | 237 | −0.04 | 24/24 | +9.09 (4/0) | −1.66 | −2.13 |
| **asks after reads** | 35 | **−16.03** | 1/9 | +0.83 | −33.3 | **−22.38 (0/7)** |
| asks directly | 4 | −50.0 | 0/2 | | | |
| empty | 15 | 0 | 0/0 | | | |

Ask/act against the key: baseline asks correctly on 27 of 39 ask samples, notes on 19; notes act where the key asks
17 times (baseline 10) and ask where the key acts 14 times (baseline 10).

**Mechanism.** The note is written before any read, so it fixes the plan before the agent sees what the reads return.
- When the plan does not depend on the reads (spoken times to compute, several tasks in a row, a value to look up and
  use), the note helps: "45 phút nữa" = 13:10 + 45 = 13:55 (train_0188), both transfers from the right account
  (train_0206, 0320), "+2000 bước" after reading today's steps (train_1371), 14:00 + 3 h (train_1312). Batch A is made
  of such requests.
- When the right move depends on what a read returns (two subscriptions match → ask which; a condition on an SMS), the
  note's plan pushes the model to act anyway: train_0780, 0857, 0974, 1164, 1537, 1689, 1713, 0931 (act where the key
  asks), train_1027 and 0782 ("chỉ đọc", stops after the read where the key acts). Batch C is made of such requests.
- Invented details in the note leak into arguments: `delay_minutes` 60 (train_1396), "xăng 92" (0960), `time` on
  workouts (0703, 0905), `action` "archive" copied from the tool name `email.archive` (1597), a wrong date overriding
  the spoken one (0701), inverted lock values (1746, 1618).

**A leak in the training notes that the checker did not catch: decisions, not values.**
- "không xác định được thì sys.ask_missing_info" appears in 72 training notes, and the key asks in all 72. In training
  the phrase is a perfect "will ask" signal; at test time the model must guess it before the read. It guessed wrong both
  ways (train_0883, 0953, 1527, 0793, 0833: asked where the key acts).
- "chỉ đọc" appears in 30 notes; in 29 the key only reads, 12 of them conditional requests where the condition turned
  out false, which the writer knew from the key.
- The checker forbade values and IDs that only a read reveals. It did not forbid stating the outcome of a read
  (ask or act, condition true or false). A future note design must stop at "read X, then decide".

**Routing rules replayed on validation** (chosen after seeing the results, so upper estimates):

| rule | validation | A | B | C | reweighted 24/32/44 |
|---|---|---|---|---|---|
| baseline everywhere | 66.71 | 79.5 | 73.0 | 58.4 | 68.12 |
| notes everywhere | 66.01 | 87.7 | 73.2 | 54.3 | 68.36 |
| notes for batch A only | 67.96 | 87.7 | 73.0 | 58.4 | 70.08 |
| notes unless the baseline reads | 68.01 | 82.9 | 74.8 | 58.6 | 69.64 |
| best of the two per sample (ceiling) | 74.68 | 89.2 | 80.4 | 66.2 | 76.27 |

A public test of "notes for batch A only" would differ from the plain file only on about 150 batch-A rows; from the
validation spread of per-sample differences (sd 0.32), its standard error is about 0.6 points overall.

**State of the final, checked now.** The final LLM is still one all-data copy (`final1`, seed 2027, public 66.68).
The averaged pair was validated on fold copies: soup − e1 +2.40 (−0.31..+5.09), soup − e1s2 (final1's seed) +1.16
(−1.81..+4.13). The four-copy final planned for 7 Nov was never trained. `models/llm` is still the 3 Nov rehearsal
LLM. GPU left (06:00 GMT+7): main 30.0 h, acc2 29.3 h, acc3 21.5 h; reset 14 Nov 07:00 GMT+7.

### Proposed next steps (waiting for the user's go)

1. **acc3, today: two more all-data copies, then public with the three-copy average.** GPU0 seed 2026, GPU1 seed 2028,
   final1's recipe and flags (`--max-hours 9.3`); then each GPU runs half of public with `--adapter
   final1,s2026,s2028` (merge_mean) and the five-copy transcripts. About 10.5 h.
2. **main, today, in parallel: the notes pair on all data at 2.0 epochs** (as validated), then public on all 634 rows.
   About 10.6 h. Needs the current code and `avg5_public_test.json` uploaded to main first.
3. **Tonight: two upload files.** (a) the three-copy average on all 634 rows; (b) the same file with the rows the input
   classifier puts in batch A at p ≥ 0.9 replaced by the notes rows. Rules fixed now:
   - (a) becomes the final LLM unless it scores below 64.68 (66.68 − 2);
   - routing is kept only if (b) − (a) ≥ +1.0 (about 1.6 standard errors).
4. **9-11 Nov: package (a).** Export the merged three-copy average on Kaggle, download about 8 GB (needs the user's
   OK), rebuild the Docker image, run the offline rehearsal, upload Docker submission 1 of 2.
5. **Only if routing passes, 11-13 Nov:** add the batch classifier and the notes difference adapter (cat LoRA:
   notes pair − three-copy average) used only on batch-A samples; Kaggle parity run; rehearsal; Docker submission 2.
   If anything is unsure, submission 1 stands.

**Batch A evidence, in numbers (8 Nov, 06:40 GMT+7, the user asked why batch A is uncertain).** Train file: 1,545
samples, 397 in batch A; 59 of them are validation, 338 trained the fold copies (all 338 have notes). Only the 59
validation samples measure the effect; the 338 were learned with their answers, and no inference was run on them.
Of the 59, 52 score the same in both runs; the +8.17 comes from 7 (6 up, 1 down). Exact sign-flip test on those 7
(uses the sizes): p = 0.047; the sign test (counts only) p = 0.125. About five slices were looked at before batch A
stood out. For a real effect: seed-to-seed batch-A swings were −3.6 to +2.0, and the same "no lookup needed" gain
appears in batch B (+7.14, 7 up / 2 down), which are independent samples. Reading: probably real, size uncertain;
public batch A (about 152 unseen samples) is the cheapest fair test.

## The user's idea: fix the leaky B/C notes and continue training from the notes checkpoint on B and C (8 Nov, 07:00 GMT+7)

Assessment, from the 40 B/C validation samples the notes made worse (hand-sorted from `why_notes.py` output):

| cause | samples | addressed by fixing the leaky B/C notes? |
|---|---|---|
| leaky phrase in the note (hedge "không xác định được thì ask", "chỉ đọc") | 7 (0883, 0953, 1527, 0793, 0833, 1027, 0782) | yes |
| note fixes the action before the lookup, model acts where the key asks (0780, 0857, 0974, 1164, 1537, 0931, 1689, 1713, 1480) | 9 | no: ordinary "list X, then cancel X" notes; B/C have 502 lookup-first training samples |
| invented detail copied into an argument (0909, 0935, 0960, 1396, 1549, 1597, 0703, 0905, 1548) | 9 | no |
| the model's own reasoning error in the note (0439, 0701, 1106, 1341, 1448, 1544, 0921, 1038, 1213, 1292, 1439, 1618, 1746) | 13 | no |
| other (0717, 0912) | 2 | — |

- 53 of the 102 leaky training notes are batch A (`contacts.search Minh; không xác định được thì ask`), so fixing only
  B/C leaves the habit taught.
- Continuing on B and C only would pull the model away from batch A (habits differ by batch); A would have to be mixed
  back in.
- `train.py` has no option to start from an existing adapter (would need `--init-adapter`). The n1/n2 checkpoints
  never saw the 386 validation samples, so the final would still need an all-data notes checkpoint, which does not
  exist (about 11 h) plus the continued run.
- A version aimed at the real cause would rewrite every lookup-dependent note (about 800, all batches) as a rule
  ("một gói khớp thì huỷ, nhiều gói thì hỏi", identical for ask and act samples) and add a checker rule against values
  absent from the gold arguments. Best case +1 to +2 overall; validation (paired half-width about ±3.9) and public
  (about ±2.8 for a whole-model swap) cannot confirm that size before 16 Nov.
- Recommendation: not now; keep the averaged final plus the batch-A public test.

Prepared, not pushed (the push needs the user's go): `scripts/plans/final_soup3.json`, acc3, two all-data E1 copies
(seeds 2026, 2028, `--max-hours 9.6`), then public on two shards with `--adapter auto:final1/adapter,{out}/s2026/adapter,{out}/s2028/adapter`. Command:
`python scripts/kg.py --account acc3 push --hours 12 --from-kernel chmchm1201/lifemate-final1 --dataset chmchm1201/lifemate-asr-exp7 --dataset chmchm1201/lifemate-avg5-public final-soup3 jobs -- --plan "$(tr -d '\n' < scripts/plans/final_soup3.json)" --deadline-hours 11.6`.

## Public test of the notes fold pair, with its no-notes twin (8 Nov 2026, 06:51 GMT+7)

The user asked for the public score of the latest model. The notes-folds run only predicted the 386 validation samples,
so no public file existed. Pushed `chmchm1201/lifemate-notes-pub` (acc3, plan `scripts/plans/notes_public_folds.json`,
`--hours 3`, about 2 h): on two shards, the notes pair (`auto:n1/adapter,auto:n2/adapter`, `--first-tokens 512`) and
then the no-notes pair trained on the same 1,159 samples (`auto:e1/adapter,auto:e1s2/adapter`), both with the
five-copy public transcripts, `--denoise --budget-s 60`.

Three upload files will be built (`scripts/notes/finalize_public.py`, `scripts/notes/route_batch_a.py`):
- **N**: notes pair, all 634 rows (the score the user asked for);
- **B**: no-notes pair, all 634 rows (same training data, so N − B is the notes effect on public);
- **R**: B with the 133 rows the input classifier puts in batch A at P ≥ 0.9 swapped for N's rows (131 of them are
  batch A by date/city, 2 batch C). R − B measures the notes on batch A only; standard error about 0.6.

Rules fixed before any public score:
- R − B ≥ +1.0: routing batch A to a notes model is worth packaging; then train the all-data notes pair. Otherwise
  the notes are closed.
- N and B are information only; final1 (66.68) stays the reference for the final until the averaged final is scored.

## Worked notes v2: task prompt for a separate Sonnet session (8 Nov 2026, 07:30 GMT+7)

At the user's request, `notes_v2/PROMPT.md` holds the full task for a new session: rewrite the notes as rules, not
outcomes (kinds K0-K4, branch-blind writer inputs for K1-K3), block invented details, a v2 checker, a leak probe
(AUC of request+note minus request alone ≤ 0.02 on ask-vs-act and write-vs-read-only, with v1 as the positive
control), `--notes package-v2`, and a prepared but unpushed `scripts/plans/notes_v2_folds.json`. No training, Kaggle,
uploads or commits in that session; it logs to `notes_v2/LOG.md` and appends one section here.

## Worked notes v2: stopped by Anthropic's safeguard, notes line closed (8 Nov 2026, 07:55 GMT+7)

Checked the separate Sonnet session's output (its `notes_v2/LOG.md` gives "~09:00" and "~09:20" for steps that file
times put at 07:34-07:38; the real times are the file times).
- Built and sound: kinds (`notes_v2_common.py`, `notes_v2/meta.json`), branch-blind inputs (`make_inputs_v2.py`, 110
  files), `notes_v2/GUIDE.md`, `check_notes_v2.py`, `leak_probe.py`, `v2_carryover.py`, `assemble_v2.py`,
  `train.py --notes package-v2`; tests 63 pass; v1 files unchanged; no validation id in any `notes_v2/` file.
- Leak probe positive control: the v1 notes add +0.18 AUC on ask-vs-act (0.82 → 1.00) and +0.19 on
  write-vs-read-only (0.74 → 0.93). The v1 notes gave the outcome away almost perfectly.
- Notes: 418 v1 notes carried over (K0 and pass v2), 741 to write; 39 written (pilot 18/20 first pass, then
  `batch_000_p2`, `batch_001_p0`). The v2 notes read as intended (both branches stated for K1/K2).
- **Stop:** two of the four writer requests were blocked by Anthropic's safeguard ("Sonnet 5.5's safeguards flagged
  this message", category reasoning_extraction, request ids req_011CgpXcvb771VCDQK3sTh1f, req_011CgpXduinxd9BnkXR3UBth).
  The session did not retry or write them by hand.
- **Decision (Claude's recommendation to the user):** do not retry, reword or hand-write around the safeguard. Close
  the worked-notes line: no v2 notes, and no v1 notes in the final solution (the v1 notes are the same kind of
  Claude-written reasoning for training another model). This also drops the batch-A routing idea. The final stays the
  no-notes E1 recipe, averaged over copies (`scripts/plans/final_soup3.json`, waiting for the user's go).

## Worked notes v2 written by Gemini, not Claude (8 Nov 2026, 08:00-08:55 GMT+7)

After the safeguard stop, the user chose to have the notes written by Gemini with their own paid key (stored in
`~/.config/gemini/api_key`, outside the repo). Checks before any data was sent: the key lists 61 models and answers on
`gemini-3.8-flash` (requests to 3.7 Flash and `gemini-flash-latest` are served by 3.8 Flash); it is on the paid tier
(a call to Gemini 3.1 Pro Preview, which the free tier lacks, succeeded), so prompts are not used to improve Google's
products; competition rule (description.md, line 257) allows synthetic data made with other services or models during
development. Prices (paid, standard, until 31 Dec 2026): 3.8 Flash 0.75 USD per 1M input tokens, 3.75 per 1M output
tokens including thinking.

**Setup.** No Claude-written note is used: Sonnet's 38 v2 notes and the 418 v1 notes that v2 would have carried over
are left out, and Gemini writes all 1,159. Claude wrote and edited no note text: the runner only joins a note onto one
line; checker failures go back to Gemini with the checker's messages, or are dropped.
- Inputs: `scripts/notes/gemini_inputs.py` → `notes_v2/gemini/inputs/` (all 1,159, same records, shuffle and order as
  `make_inputs_v2.py`; branch-blind for K1-K3; asserted free of validation ids).
- Runner: `scripts/notes/gemini_notes.py` (write / fix / assemble / cost). System instruction = `notes_v2/GUIDE.md` with
  its input and output paragraphs reworded for an API call (rules and made-up examples unchanged), JSON-schema output,
  10 samples per call, model default thinking and temperature, every request checked for validation ids, every call's
  tokens and cost logged to `notes_v2/gemini/usage.jsonl`, spending cap per command.
- Pilot (the 20 samples of `notes_v2/inputs/pilot.txt`, the Sonnet pilot): 18/20 first pass (Sonnet 18/20), 20/20 after
  one fix round, 0.068 USD; read by hand, no outcome leak (K1 ask and act samples carry the same rule; every K2 note has
  both branches). Gemini notes are shorter (23 words mean, Sonnet 32).

**Full run, 08:12-08:40.** First pass 1,039/1,159 (89.6 %). Fix round 1: 109 of 120 failures fixed. Fix round 2 was
stopped by the 4.8 USD cap before any call, so 11 notes are dropped (0.95 %; K1 9, K2 1, K0 1; option values or parameters
the key does not set, a missing first tool, a missing fuel grade ID). Cost **4.825 USD** (pilot 0.068; first pass 3.085,
116 calls of 13.8k prompt and 3.7k thinking tokens; fixes 1.672, 77 calls of 5.3k prompt and 4.6k thinking tokens).
The estimate given to the user was about 3.7 USD: the fix calls cost far more per note than assumed.

**Result.** `src/lifemate/notes_v2.jsonl` (`train --notes package-v2`): 1,148 notes (K0 461, K1 305, K2 307, K3 10,
K4 65), 21.0 words mean (max 37), 37.9 Qwen tokens mean (max 82). No validation id; no branch phrase of the checker in the
622 K1-K3 notes; "không xác định được" and "chỉ đọc" appear nowhere. Tests 63 pass; v1 files unchanged.

**Leak probe** (`leak_probe.py`, 5×5 repeated CV, AUC of request+history, then plus the note):

| Notes | K1 asks vs acts | K2 writes vs read-only |
|---|---|---|
| v1 (Claude, positive control) | 0.825 → 1.000, gain +0.175 | 0.757 → 0.955, gain +0.199 |
| Gemini v2 | 0.829 → 0.860, gain **+0.030** (se 0.003) | 0.761 → 0.792, gain **+0.031** (se 0.005) |

The bar in `notes_v2/PROMPT.md` was +0.02, so both are 0.01 over it. Post hoc controls (`probe_controls.py`, same
samples and folds), with outcome-free "notes":

| Note used | K1 gain | K2 gain |
|---|---|---|
| Gemini v2 | +0.030 | +0.031 |
| C1: the writer's input minus request and history | +0.013 | +0.018 |
| C2: only the calls shown to the writer and must_include | +0.040 | −0.022 |
| M: Gemini v2 with tool and parameter names masked | +0.031 | +0.032 |

- K1: the outcome-free shown calls add more than the notes (+0.040), so the K1 residual is what the writer was shown
  (the first read's query, the decision tool), not the outcome. Its top note n-grams are tool and contact names.
- K2: +0.013 above C1. All 30 read-only K2 notes were read: none states an outcome; each has both branches, and five are
  read-only by request (both branches only report). "thì thôi" is in 29 of the 30 read-only notes and 134 of 277 write
  notes: a read-only answer is possible only when the request has a do-nothing branch, and the note makes that branch
  explicit. Judgement: no outcome leak; the residual is request structure made explicit. The miss of the 0.02 bar is
  recorded here, not hidden.

**Prepared, not pushed:** `scripts/plans/notes_v2_folds.json` = `notes_folds.json` with `--notes package-v2` in both
trainings, outputs `m1`, `m2`, `notes2_eval`, and the optional control step removed (it needed `lifemate-soup-llm`), so
it needs only `auto:medium_train.json` and `auto:avg5_train.json`. A first sed left the second training (`--seed 2027`)
on `--notes package` (v1); caught by the plan check and fixed.

Account: acc2 (29.3 GPU h left) has `dangvudinh/lifemate-asr-exp7` (`medium_train.json`, same size as acc3's) and lacks
the five-copy validation transcripts; `outputs/asr-avg5/avg5_train.json` (608,779 bytes, the size of acc3's file) would
be uploaded as `dangvudinh/lifemate-avg5-transcripts`. acc3 (20.2 h) stays for the averaged final, which needs the
final1 kernel output there; acc3 cannot hold both runs. Commands (need the user's go):
1. `python scripts/kg.py --account acc2 upload lifemate-avg5-transcripts outputs/asr-avg5/avg5_train.json -m "five-copy averaged train transcripts"`
2. `python scripts/kg.py --account acc2 code -m "notes v2 by Gemini, --notes package-v2"`
3. `python scripts/kg.py --account acc2 push --hours 11.5 --dataset dangvudinh/lifemate-asr-exp7 --dataset dangvudinh/lifemate-avg5-transcripts notes2-folds jobs -- --plan "$(tr -d '\n' < scripts/plans/notes_v2_folds.json)" --deadline-hours 11.2`

**Decision rule, fixed before the run:** the v2 notes pair (m1+m2) against the no-notes pair on the 386 validation
samples (0008, 66.71, paired). The notes go on to an all-data notes pair for the final (about 11 h) only if the gain is
at least +1.0 overall and neither half (random 202, apps 184) is lower by more than 1.0. Otherwise the notes line closes.

## Public files of the notes-pub run (8 Nov 2026, 08:50 GMT+7)

`chmchm1201/lifemate-notes-pub` finished (four infer steps, exit 0; notes pair 61 and 64 min, no-notes pair 45 and 48
min). Built with `finalize_public.py` and `route_batch_a.py`, 634 rows each, format as final1:
- **B** `outputs/notes-pub/public_base.jsonl`: no-notes fold pair; 339 rows with final1's calls; 8.8 s mean, 29.6 s max.
- **N** `outputs/notes-pub/public_notes.jsonl`: v1-notes fold pair; 297 rows with final1's calls; 11.0 s mean, 36.1 s
  max (one row over 30 s on the T4).
- **R** `outputs/notes-pub/public_routed.jsonl`: B with the 133 rows at P(batch A) ≥ 0.9 taken from N (131 A, 2 C);
  45 of them have different calls.
N and R come from the v1-notes model (Claude-written notes): information only, never part of the final. R − B tells
whether notes help batch A on public, evidence for the v2 decision; the earlier rule (R − B ≥ +1.0) now applies to a
possible batch-A use of v2 notes, not of v1.

## Public scores of B and R: batch-A routing fails; recommendation to close the notes line (8 Nov 2026, 08:55 GMT+7)

The user uploaded two of the three notes-pub files (portal, 8 Nov 08:51):

| File | What it is | Public |
|---|---|---|
| B `public_base.jsonl` | no-notes fold pair e1+e1s2, five-copy speech (the 0008 setup) | **65.07** |
| R `public_routed.jsonl` | B with the 133 rows at P(batch A) ≥ 0.9 from the v1-notes pair | **63.79** |
| final1 (6 Nov, for reference) | one all-data copy, five-copy speech | 66.68 |

- **R − B = −1.28.** Rule fixed before the scores (section "Public test of the notes fold pair", 06:51): R − B ≥ +1.0
  to package batch-A routing. Fails by 2.28 points.
- R and B differ only on the 45 swapped rows whose calls differ (29 of them end in a different state). −1.28 points × 634
  rows / 100 = about −8.1 row scores: on those 45 rows the notes model lost about 8 samples' worth, net. The standard
  error of R − B was put at about 0.6, so this is about 2 standard errors below zero, not just bad luck against a real
  gain.
- What the notes model did differently on those 45 rows: same tools with other arguments 17, more calls 11, asks where B
  acts or reads 7, acts where B asks 5, other tools 4, fewer calls 1.
- Validation had batch A +8.17 from a handful of changed samples (sign test p 0.125, exact sign-flip p 0.047). Public,
  with 45 changed rows, shows the opposite. The batch-A gain did not carry over; the most likely reading is luck on a
  small validation slice.
- B is 0008's public counterpart: holdout 66.71 → public 65.07. final1 (66.68) beats it by 1.61 with one copy trained on
  all 1,545 samples against two copies trained on 1,159: more data counts on public. The planned final (averaged
  all-data copies) is unaffected.
- Ledger: `lb 0008_harm-check5-avg5asr 65.07`; `0010_notes-route-a` (LB-only) 63.79.

**Consequence for the Gemini v2 notes.** Their case was to keep the help v1 seemed to give (explicit requests, batch A)
and remove the leaks that hurt lookups (batch C). Public now says the batch-A help is not there. Batch A is mostly
kind K0, whose v2 notes are the same shape as v1 (418 of 462 v1 K0 notes already passed the v2 checker), so a v2 model
would most likely lose there too, and the leak fix can at best bring B and C back to the no-notes level. Expected gain
of v2 about zero or below, against 9.5 GPU hours for validation plus about 11 for an all-data pair before 16 Nov.
**Recommendation (Claude): do not push the v2 validation; close the notes line (v1 and v2).** `src/lifemate/notes_v2.jsonl`,
the inputs, scripts and plan stay in the repo as a record; nothing in the final uses notes. The GPU hours go to the
averaged final (`scripts/plans/final_soup3.json`, acc3), still waiting for the user's go.

## Gemini v2 notes: the last 11 fixed, none dropped (8 Nov 2026, GMT+7)

- User's go: spend up to the 80k VND left on the Gemini key to fix the 11 dropped notes.
- Fix round 3 (`gemini_notes.py fix ... --rounds 4 --budget-usd 6.8`, 10 calls): 0 of 11 passed, 0.377 USD (about 10k VND);
  total Gemini spend 5.20 USD (logged prices; Google billing has the exact charge).
- Cause: the checker contradicted itself, not Gemini. A word the key requires was also flagged as an invented detail when it
  is a parameter or option value of another named tool: `phone` (decision parameter of ewallet.topup_mobile, also an option of
  bill_payment.list_bills; 4 samples), `contact_id` of phone.call, `program` of loyalty.get_points (3), `volume` (asked
  parameter, also an option of tv.control's action; 1), and `ron95` when the request says "RON 95" with a space (3).
- Checker fix (`check_notes_v2.py` R2): a parameter name or option value that the key itself sets (any shown call's
  parameter, the decision parameter, an asked parameter, or a value of a shown call) is not an invented detail; option values
  are also matched against the request with spaces and case removed. Tests 63 passed.
- Re-assembled: 1,159 of 1,159 samples have a passing Gemini note (0 dropped), 1,065 first pass, 21.0 words mean.
  Only the 11 notes are new; no other note changed. No note text was written or edited by Claude.
- The notes line stays closed (public R − B = −1.28, section above); this only completes the record.

## Independent read-through of the v2 notes: NOT READY (8 Nov 2026, GMT+7)

An Opus reviewer read all 1,159 notes by hand (no code) against GUIDE.md and checked 9 against the full gold. Verdict:
not ready. No outcome leaks found, dates and numbers correct, but an estimated 6-8 % of notes (about 70-90) contradict gold
or leave out calls, plus 5-10 % with minor gaps:
- the "cut at the first read" rule ties the K1 rule to a read of another sub-task (0412, 0041, 0110, 0145: bill list then
  "khớp đúng một thì topup", gold does contacts.search, topup, contacts.search, transfer; food orders 0150, 0257 ...);
- calls after the decision tool dropped (0144 drops smart_home.climate_set 26; get_menu without place_order; transfers
  without banking.list_beneficiaries);
- invented branches (0002 "mưa thì thôi, không mưa thì thôi").
Claude confirmed 0412, 0144 and 0002 against gold. 4 of the 11 notes added today are among the wrong ones: the checker
fix let them pass, but the notes had real faults the checker never tested for.
Decision: not trained on; the notes line stays closed. Fixing would need a new input cut, a "every gold write tool named"
check, regeneration and a 9.5 GPU-hour validation, for an expected public gain near zero.

## Gemini v2 notes, second pass over 186 notes after the review (8 Nov 2026, GMT+7)

- User's go: fix the notes with Gemini, 69k VND left on the key; cap set at 7.5 USD total (at most 2.3 USD new).
- Checker (`check_notes_v2.py`, branch-blind notes): every tool the key calls must be named (an ask counts as the tool it
  asks for); "thì thôi, không ... thì thôi" rejected. 186 notes failed (184 missing a tool, 2 both-thôi): top missing
  banking.list_beneficiaries 40, contacts.search 38, banking.get_balance 19, food_delivery.place_order 18.
- Inputs (`scripts/notes/redo_v2.py` → `notes_v2/gemini/inputs_r2/`): the v2 block plus every installed tool with its
  description. The key's later calls are still hidden: K1 answers that ask stop early (25 % have other calls after the cut
  against 55 % when acting), so a full tool list would tell the branch; the installed list is the same either way.
  The redo instruction (`REDO_LEAD` in gemini_notes.py) asks for every sub-task, the lookups that supply IDs, and each
  K1 rule tied to the lookup that finds that item. Assembly: redo notes (`gm_batch_NNN_r2*`) replace the old ones.
- Result: 149/186 first pass, 36 fixed in round 1, 1 in round 2; 1,159/1,159 notes pass, 0 dropped; mean 22.1 words
  (redo notes about 31), max 51 words / 97 tokens. Cost 1.39 USD (about 36k VND); total Gemini 6.59 USD.
- Leak probe: K1 ask-vs-act gain +0.034 (before +0.034), K2 write-vs-read-only +0.035 (before +0.031). Unchanged.
- No note text written or edited by Claude. Next: a second independent hand review (Opus).

## Second independent review: NOT READY but close; 56 template notes dropped (8 Nov 2026, GMT+7)

Opus hand review (no code; read ~1,000 notes, 24 against full gold, so counts are indicative): no outcome leaks; missing
sub-tasks mostly fixed (climate_set, place_order, topup+transfer chains); untouched explicit notes 11/11 correct against
gold. Serious errors about 5-7 %, now concentrated in templates:
- food head count "trừ 1 / trừ mình": the chat's member list already excludes the user (gold quantity = member count;
  Claude confirmed train_0092);
- "; rồi ..." after the sys.ask_missing_info branch (Claude confirmed train_0275);
- K1 rule tied to banking.get_balance / from_account_id (confirmed train_0012); savings branch without list_beneficiaries;
- invented conditions or wrong order: 0002 (confirmed), 0136, 0412, 0418, 0543, 0805, 1580, 0062, 0177 and others named.
Action (no money): `notes_v2/gemini/checks/review2_drop.json` lists 56 samples (these patterns by regex plus every id the
review named); `assemble` drops them, so they train without a note. Package: 1,103 notes, 56 dropped (4.8 %),
mean 21.6 words. The reviewer would call the file "ready with caveats" after this, and expects a training effect between
−1 and +0.5 public points; the notes line stays closed unless the user decides to test it.

## Full hand review of every note (six Opus readers, no code): 48 more dropped, 1,055 notes left (8 Nov 2026, GMT+7)

Review file: each kept note beside its request, last 6 history turns, and the gold calls with (cut) results, split into
six parts of ~184 (scratchpad `review/part1-6.md`). Each reader read every sample of its part.

| part | read | good | minor | bad | unclear |
|---|---|---|---|---|---|
| 1 | 184 | 170 | 6 | 6 | 2 |
| 2 | 184 | 162 | 10 | 10 | 2 |
| 3 | 184 | 165 | 9 | 8 | 2 |
| 4 | 184 | 167 | 8 | 8 | 1 |
| 5 | 184 | 168 | 4 | 6 | 6 |
| 6 | 183 | 166 | 8 | 8 | 1 |
| all | 1,103 | 998 (90.5 %) | 45 | 46 (4.2 %) | 14 |

- No outcome leaks found by any reader.
- Bad-note patterns: a second lookup inside a K2 branch with no one-match-or-ask rule where gold asks (0205, 0282, 0328,
  0065, 0172); invented "có thì …, không thì thôi" (0476, 0277, 0292, 0450, 0466, 1721, 0315, 0696); independent calls
  in another order (0409, 0072, 0143, 0173, 0289, 1124, 1306, 1395, 1166); a step after the ask branch (1447, 1146,
  1244); writes where gold asks for a second missing value (0936, 1123, 1347, 1476); a wrong phone number (0474).
- Unclear: 12 of 14 cite facts from turns cut from the review file; Claude checked the full history and they are there.
  Dropped: train_1552 (16:00 not in the history) and train_0329 (fan branch, no history).
- All 46 bad + 2 unclear added to `notes_v2/gemini/checks/review2_drop.json` (104 ids in total with review 2);
  results in `review3_bad.json`. Package: 1,055 notes, 104 samples without a note (9.0 %). Tests 63 passed.
- Checker flake: the v1 arithmetic check depends on PYTHONHASHSEED (first-pass count 1,037-1,039 across seeds); one run
  dropped train_1400, whose sum is correct. Seeds 0, 1, 2 all give 1,055 notes; the package is from such a run.

## How to train on the v2 notes: research and recommendation (8 Nov 2026, GMT+7)

The user asked for the best training method for the 1,055 reviewed notes, from web research and `eda.md`.

Research:
- Distilling step-by-step (Hsieh et al., ACL Findings 2023, Table 2, T5-220M, full data): rationale + label as ONE
  output sequence (our v1 format: note, then calls) vs standard finetuning: e-SNLI 88.88/88.38, ANLI 43.50/43.58,
  CQA 61.37/62.19, SVAMP 63.00/62.63, sometimes worse. Rationale as a SEPARATE task with a task prefix (multi-task,
  L = L_label + λ L_rationale), no rationale at test time: 89.51 / 49.58 / 63.29 / 65.50, better on all four.
- Post-Semantic-Thinking (arXiv 2404.09170): with the rationale before the answer, rationale errors carry into the answer.
  Our v1 check agrees: 31 of the 40 validation samples v1 made worse were test-time note effects (plan fixed before the
  lookup 9, invented detail copied into an argument 9, the model's own note error 13).
- Short reasoning suits small models (Li et al. 2025, "Small Models Struggle to Learn from Strong Reasoners"; arXiv
  2604.02155, 8-16 reasoning tokens best for a 1.5B model on BFCL, prompting only). The v2 notes average 21 words.
- Ask/act decisions: preference training (When2Call, NAACL 2025, RPO) and rule-reward RL (Tool-N1, ICLR 2026) are
  the strongest levers, but they need new training code and far more GPU than can be validated by 16 Nov.

Recommendation: notes as a training-only side task (distilling step-by-step), not as test-time text. Main examples
unchanged (E1 recipe, 2 epochs); each noted sample adds one example with a plan-mode tag in the system prompt whose
target is the think block (restated request + note) and nothing after it, used once per run. Test-time prompts and the
Docker package are unchanged. Cost: about 1-2 h of code and tests; one fold pair on main (idle GPU), about 9-9.5 h
training (+264 steps of side task over 858) + 45 min validation. Expected 0 to +2 points; the validation half-width is
about ±3.9, so a real +1 cannot be confirmed (P(pass a +1.0 bar | no effect) ≈ 0.31, | −1 effect ≈ 0.16).
Decision rule, fixed now: into the final only if validation ≥ 67.71 (+1.0 over 0008), neither half lower by more than
1.0, and no note written in normal mode. All-data copies with the side task need about 11-12 h, so the side
examples would be trimmed to fit the 12 h session. Waiting for the user's go; the averaged final on acc3 is
independent and should go first.

## Notes side task and faster decoding: code, checks, runs (8 Nov 2026, 13:30 GMT+7)

The user said go: add the side task, push its validation run on main and the averaged final on acc3, verify the work,
and speed up training and inference where possible.

**Side task (`train --notes-aux package-v2`), distilling step-by-step.** Each of the 1,055 noted samples adds one
plan-only example, used once per run (half in each epoch); the main conversations are encoded exactly as without it.
- `prompts.encode_plan_example`: the sample's own prompt with `PLAN_TAG` ("[Chỉ viết ghi chú kế hoạch]") after the
  latest request, the think block opens, the restated request follows without loss, and the loss falls on the note
  only. Nothing follows the note: no `</think>`, no call, no end of turn, so the model never learns to stop after
  thinking. Change from the plan above: the tag sits after the request rather than in the system prompt (the most local
  signal, and the system prompt stays exactly the test-time one).
- Same transcripts as the main conversations (noisy, exp7), no name masking (the note names real tools), history calls
  without labels, tool-drop 0.5 like the main conversations except for apps the note names (`note_apps`).
- `schedule.side_by_epoch` / `epoch_order` / `planned_steps`: side examples in exactly one epoch each, their own random
  streams (seed + 11, + 13), steps = ceil((main × epochs + side) / 4). Without the option all three give the old values.
- Checks: 72 tests pass (9 new in `tests/test_plan_aux.py`, one with the real tokenizer on 53 real notes: the trained
  tokens are exactly the note, the tag appears once, every app the note names is in the tool list, no validation id).
  CPU run of `train.main` on a tiny random Qwen3.5 with the real data and the full E1 recipe: with and without the
  option, the 1,723 main encodings are identical; 1,052 side examples (3 over 3,700 tokens), mean 1,790 tokens
  against 1,804 for the main conversations, so +30 % tokens: 1,121 planned steps against 858, about 9.45 h on a T4.

**Keep-or-drop rule (fixed in the section above, restated before any result).** Into the final only if the fold pair
scores at least 67.71 on the 386 validation samples (+1.0 over 0008), neither half (random, held-out apps) is lower by
more than 1.0, and no note is written in normal mode. `scripts/notes/compare_aux.py` applies it; "note in normal mode" =
the first think block holds a second line or a catalog tool name (calibrated: 0 in 0008, 385 of 386 in the v1 notes run).

**Faster decoding (`infer --lookup N`, off by default).** Prompt lookup: the tokens that followed the latest earlier
occurrence of the last 1-3 tokens are checked in one forward pass; greedy tokens are kept up to the first mismatch,
plus the model's own token there. The linear-attention layers keep a running state that cannot be cut back, so
`snapshot_cache`/`restore_cache` copy it (24 layers, about 48 MB) before a pass with a guess and put it back when part
of the guess is rejected; the attention caches are cropped and the kept tokens are fed again with the next pass.
The guess only decides how many tokens one pass checks, never which token is chosen. CPU tests on a tiny random
Qwen3.5 (`tests/test_lookup.py`, 4 tests): same tokens as the one-token loop over three turns on one cache, with
natural guesses (576 tokens in 343 passes, 233 guessed tokens kept, 38 rollbacks) and with deliberately corrupted
guesses; stop token and token limits kept. On a T4 in fp16 a pass over several tokens can round differently from
one-token steps, so it is measured before use. Rule, fixed now: `--lookup` goes into later runs and the package only if
the 193 samples of shard 0 give identical calls (up to 3 differing samples whose summed score is not lower) and the
mean seconds per sample fall by at least 15 %.

**Training speed.** No safe gain found: flash-linear-attention measured 8 % slower on the T4 (earlier), batch 1 has no
padding to remove, gradient checkpointing is needed for 3,700-token conversations in 15 GB, and the loss already runs
only on labelled positions.

**Runs.**
- `chmchm1201/lifemate-final-soup3` (acc3) pushed 13:17 GMT+7, plan `final_soup3.json` unchanged (two all-data copies,
  seeds 2026/2028, then public with the three-copy soup). Code uploaded first; the options it does not use are off.
- `chmchm1201/lifemate-lookup-check` (acc3) pushed 13:24 GMT+7, plan `lookup_check.json`: the 0008 pair (e1, e1s2) on
  validation shard 0 (193 samples), GPU0 plain, GPU1 `--lookup 10`, same machine. The plain side must also reproduce
  `harm-check5` shard 0 (drift check).
- `tranbadat/lifemate-asr-text` (main, new): `medium_train.json` and `avg5_train.json`, byte sizes equal to acc3's copies.

### Results so far (8 Nov 2026, 14:05 GMT+7)

**Correction to the section above.** The first CPU smoke test was stopped by its own 50-minute command time limit at
step 840 of 1,121 (past the epoch boundary, no errors), before its final checks ran; the "main encodings identical"
line above had been written from matching counts only. Re-run at 13:58 with the same real training loop and the
gradient step replaced by a recorder (`scratchpad/e2e/run_e2e_fast.py`); every check now asserted and passed:
the 1,723 main encodings are identical with and without `--notes-aux`; all 1,716 main conversations were used exactly
twice and 1,052 side examples exactly once (3 too long, never used); 1,121 steps = planned; loss on the note only.

**Lookup check** (`chmchm1201/lifemate-lookup-check`, both T4s, 33.3 and 22.6 min; `scripts/lookup_compare.py`):
on validation shard 0 (193 samples), e1+e1s2 pair:
- plain run = `harm-check5` shard 0 on all 193 samples (no drift);
- mean seconds per sample 8.92 → 5.58 (−37.4 %), slowest 20.54 → 12.08 s; score 63.48 both;
- calls differ on 3 samples, all free-text near-ties in fp16 (restated request "khăn băng tam giác" vs
  "khăn băng, tam giác", "dùm" vs "giùm"; an e-mail body "Từ tháng sau" vs "Từ tháng 11/2026"), same scores;
- 7,550 passes for 19,144 tokens (2.54 tokens per pass), 11,594 of 58,486 guessed tokens kept, 5,547 rollbacks.
- **Decision (rule fixed above): USE `--lookup 10`** in later inference runs and in the package command
  (`solve --lookup 10`); the two running jobs keep the plain decoder (the final's public file and the side-task
  validation stay comparable with earlier runs).

**Side-task fold pair** `tranbadat/lifemate-notes-aux` (main) pushed 14:01 GMT+7, plan `notes_aux_folds.json`
(`--max-hours 10.0`, `--deadline-hours 11.6`, 12 h), code uploaded to main first. Expected: training ~9.5 h, validation
~40 min, done about 00:30-01:00 GMT+7. Then `python scripts/kg.py --account main collect notes-aux` and
`python scripts/notes/compare_aux.py outputs/notes-aux/aux_eval outputs/harm-check5/avg5_eval`.

### Averaged final finished (8 Nov 2026, 23:50 GMT+7)

`chmchm1201/lifemate-final-soup3` (acc3) COMPLETE at 23:45 GMT+7: both trainings exit 0 (s2026 and s2028, 1,051 steps,
2.0 epochs, 2,102 conversations, no side examples, ~570 min, peak 13.0 GB), public inference with the three-copy soup
(final1 + s2026 + s2028, avg5 speech, plain decoder) exit 0, ~50 min per shard, mean 9.15 s per sample, slowest 41.7 s,
no errors. Merged file `outputs/final-soup3/submission_final_soup3.jsonl` (also `public_soup3/submission.jsonl`):
634 rows, 634 unique ids = final1's id set, in final1's order; 396 rows identical to final1's public file, 38 empty
call lists (final1 also 38). No validation score (all-data models); the public score after the user's upload decides
it against final1 (66.68). Adapters stay on Kaggle in the kernel output (s2026/adapter, s2028/adapter).

### Side-task fold pair: KEEP (9 Nov 2026, 00:50 GMT+7)

`tranbadat/lifemate-notes-aux` COMPLETE 00:35 GMT+7. m1 (seed 2026) and m2 (seed 2027): 1,121 steps, 1,716 main
conversations used twice, 1,052 side examples once, 553 / 591 min, peak 13.0 GB; validation with the m1+m2 soup (avg5
speech, plain decoder), 28-29 min per shard, all exit 0.

`scripts/notes/compare_aux.py outputs/notes-aux/aux_eval outputs/harm-check5/avg5_eval` (decision in
`outputs/notes-aux/decision.json`):
- overall 71.57 vs 66.71: **+4.85** (paired bootstrap 95 % CI +1.43..+8.32), 44 wins / 29 losses;
- batch A +9.19, B +4.99, C +3.42; random half +6.02, held-out-app half +3.57;
- notes written in normal mode: 0 (baseline 0); mean 8.43 s per sample (baseline 9.59), slowest 20.2 s (40.8);
- rule: all four parts pass, **KEEP**.

Leak checks before trusting the jump: none of the 1,055 notes is for a validation sample (train.py also refuses that);
the 535 note input/output files under `notes_v2/` hold only the 1,159 training-pool ids, none of the 386 validation
ids; the 14 notes naming a held-out app (door_lock, fitness, ...) all belong to samples that use that app themselves,
and the main training data has 47-74 such samples per held-out app anyway. Seeds differ from 0008's pair, but the
notes v1 pair with the same setup landed at 66.01 (-0.70), so seed noise of this size is about ±1, not +5.
Ledger: 0012_notes-aux (parent 0008), 0011_final-soup3 (LB-only, awaiting the public score).

### Public run of the side-task pair (9 Nov 2026, 05:05 GMT+7)

`tranbadat/lifemate-public-aux` (main) pushed, plan `scripts/plans/public_aux.json`: public test with the m1+m2 soup
(attached from `tranbadat/lifemate-notes-aux`), avg5 speech, `--denoise --lookup 10`, two shards, 1.5 h limit.
`tranbadat/lifemate-asr-text` versioned first with `avg5_public_test.json` (same bytes as acc3's copy). Then collect,
merge, check 634 rows; the user uploads it. Compare with final1 public 66.68 and the 0008 pair's public 65.07.
- **final-soup3 public score: 69.00** (user upload, 9 Nov 2026), +2.32 over final1 (66.68): averaging three all-data
  copies helps on public as two did on validation (0007, +2.40). Current best public file:
  `outputs/final-soup3/submission_final_soup3.jsonl`.
- `lifemate-public-aux` COMPLETE 05:38 GMT+7 (30-31 min per shard, exit 0): 634 rows, same ids as final-soup3,
  374 rows identical to it, 37 empty call lists, no errors, mean 5.40 s per sample (lookup on), slowest 14.9 s,
  no note in any first think block. File for the user: `outputs/public-aux/submission_public_aux.jsonl`.
- **m1+m2 public score: 67.61** (user upload): +2.54 over the 0008 pair's 65.07 (same 75 % data), about half the
  validation gain (+4.85); below final-soup3 (69.00, all data, three copies). Ledger 0013.

### Without retraining: what the papers say, and a weight-arithmetic candidate (9 Nov 2026)

Question (user): can the side task be added to the saved all-data copies instead of retraining them?
- Continued training from a saved model, with the old data replayed and the learning rate re-warmed and re-decayed,
  matched full retraining at a fraction of the compute (Ibrahim et al. 2024, up to 10B); learning skills one after
  another forgets unless some earlier data is mixed back in (Dong et al., ACL 2024, DMT; Scialom et al. 2022, 1 %
  rehearsal); LoRA forgets less than full fine-tuning (Biderman et al. 2024); warm-started networks can generalise
  worse than fresh ones (Ash & Adams 2020). No source adds a side task after training; distilling step-by-step trains
  it jointly from the start. Verdict: continuing can come close to retraining, not beat it; it would need a check.
- Weight arithmetic needs no training: task analogies (Ilharco et al., ICLR 2023) add (B - A) to C; on sentiment with
  T5 the analogy beat the auxiliary model in all 6 cases and closed 20-79 % (median ~55 %) of the gap to a model
  trained on the target (Table 4). LoRA modules compose the same way (Zhang et al., NeurIPS 2023). The AIMO-2 Kaggle
  winner merged two differently trained checkpoints linearly (0.3 CoT + 0.7 TIR): maj@16 69.1 vs 66.8 / 62.9 alone.
- Candidate "analogy": final1, s2026, s2028 at +1/3 each, m1 and m2 at +1/2, e1 and e1s2 at -1/2 (seeds pair up:
  e1/m1 2026, e1s2/m2 2027; same 75 % data and recipe, only the side task differs). The soup code already merges exact
  deltas (PEFT "cat"); checked on a tiny Qwen3.5 that "cat" with negative weights gives the exact weighted sum of the
  deltas (worst relative error 5e-7, scratchpad arith/check_cat.py). Expected public ~70.3 (69.0 + ~55 % of +2.54);
  public differences under ~2.5 points can be luck. Proposed rule: >= 70.0 use it; below, fall back to the
  continued-training check on e1/e1s2, full retraining last. Waiting for the user's go (the m1/m2 adapters, 2 x 244 MB,
  must be copied from main to acc3, where the other five are).
- **Go given (user, 9 Nov).** Code: `--adapter-weights` for `infer` and `--llm-weights` for `export_models` (one weight
  per adapter, fractions and negatives allowed; `merge_mean` takes the weights, the mean stays the default); tests
  `tests/test_adapter_weights.py` (exact weighted sum with negative weights, plain mean unchanged, a single scaled
  adapter, weight parsing), full suite 80 passed. All seven adapters share r=32, alpha=32, targets and base.
  m1/m2 adapters downloaded from `tranbadat/lifemate-notes-aux` (243,848,336 bytes each, 200 A + 200 B fp32 tensors,
  configs identical to the earlier collect) and uploaded to the private dataset `chmchm1201/lifemate-aux-adapters`;
  code versioned on acc3. `chmchm1201/lifemate-public-arith` (acc3) pushed, plan `scripts/plans/public_arith.json`:
  final1, s2026, s2028 at +1/3, m1, m2 at +1/2, e1, e1s2 at -1/2; avg5 speech, `--denoise --lookup 10`, two shards.
  Rule (fixed above): public >= 70.0 use it, no retraining; below, the continued-training check next.
- `lifemate-public-arith` COMPLETE (31-32 min per shard, exit 0). Log: all seven adapters resolved to the intended
  folders; merge weights +1/3 x3, +1/2 x2, -1/2 x2, sum 1.0, on both GPUs. File
  `outputs/public-arith/submission_public_arith.jsonl`: 634 rows, final-soup3's ids and order; 361 rows identical to
  final-soup3, 366 to m1+m2, 213 to neither; mean 5.22 s per sample, slowest 13.9 s, no errors, no note in any first
  think block, no unknown tool names; 2.34 calls per row (final-soup3 2.43, m1+m2 2.35).
  **Defect seen in neither parent:** 17 malformed tool calls in 9 rows (final-soup3 0, m1+m2 0), all the same slip:
  `sys.ask_missing_info` written with `tool_name`/`params` at the top level instead of inside `arguments` (in 5 rows
  with `name` in place of `tool_name`); the agent's repair turns (24, vs 5 and 7) repeat it, so those asks are lost
  (44 empty rows vs 38 / 37). Worst case cost about 9/634 = 1.4 points. A few rows also end with "Xong." without the
  call both parents made (e.g. public_0674 parking.end_session). Likely cause: the analogy steps outside the region
  the trained copies span (negative weights), which a plain soup never does.
  Rule unchanged (>= 70.0 use it); added before the score: between 68.6 and 70.0 the 9 lost asks could explain the
  shortfall, so a version with a parser fix for this one slip would be run once before moving on.
- **public-arith public score: 65.06** (user upload): -3.94 vs final-soup3 (69.00), below m1+m2 (67.61) and final1
  (66.68). Far below the 68.6 bar: weight arithmetic is DROPPED. The 9 lost asks explain at most 1.4 points; the rest
  is broader damage (213 rows differ from both parents). Lesson: with our LoRA copies, a side-task "difference"
  between two runs is not a clean direction (it carries each run's own quirks); stepping outside the copies with
  negative weights hurts, while plain averages of same-recipe copies (all weights positive) keep helping. The papers'
  analogies (Ilharco 2023) did not carry over here; my estimate (~70.3) was wrong.

### Frozen three-copy soup plus one new adapter with the side task: research, not run (9 Nov 2026, 11:30 GMT+7)

Question (user): freeze the soup of the three all-data copies (final1, s2026, s2028), add one new LoRA and train only
that on the main data plus the side task, instead of retraining four copies.

How it would run here: merge the three adapters into the fp16 base at +1/3 each (`merge_mean`, as `export_models`
does), add a fresh r=32 LoRA (B = 0, so step 0 is exactly final-soup3) and train it with the m1/m2 recipe; inference
`--adapter final1,s2026,s2028,new --adapter-weights 1/3,1/3,1/3,1` reproduces it exactly, all weights positive. About
1-1.5 h of code (`train --init-adapters/--init-weights`) and tests.

What the papers show:
- Chain of LoRA (COLA; Xia, Qin & Hazan 2024, arXiv 2401.04151) is the closest method: tune a LoRA, merge it, start a
  fresh one. Every link trains on the same task data; mean gain about +1.5 points over plain LoRA at the same 5-epoch
  budget (OPT-1.3B on 7 tasks, Llama-2-7B on 5, 1,000 training examples each), many gains inside the seed spread, and
  the authors call the results preliminary. No link adds a different or auxiliary objective.
- Average-then-continue schemes (Fusing finetuned models, Choshen et al. 2022; ColD Fusion, Don-Yehiya et al., ACL
  2023; WARP, Ramé et al. 2024): an average is a good starting point, but every round trains SEVERAL copies from it
  and averages them again; none stops at one continued copy. SWA (Izmailov et al., UAI 2018): single runs settle at
  the edge of the good region and averaging reaches its centre, so one new run from the soup gives back part of the
  averaging gain (here +2.32 public for three copies vs one; ~21 % of samples change between two runs of a recipe).
- Continual learning with LoRA (SLAO "Merge before Forget", arXiv 2512.23017; IBM, arXiv 2410.14753): a merged adapter
  plus a new one, with replay, keeps the old skills; joint training and sequential training with replay are both
  effective when the old data is available. These measure retention, not a side-task gain added on top.
- Order of an auxiliary task: no paper found that adds one after the main training. Joint vs sequential results are
  mixed (Weller, Seppi & Gardner, ACL 2022: multi-task better when the target set is smaller than the supporting set,
  intermediate training otherwise; Lindsey & Lippl 2023: the two orders learn different features). Distilling
  step-by-step, the source of our +4.85, trains the rationale task jointly from the start.
- Warm start (Ash & Adams, NeurIPS 2020): further training on data the network has already fitted generalises worse
  than a fresh start, and the gap grows with the share of data seen in the first phase (here 100 %, two epochs).

Cost and detectability here:
- One all-data copy with the side task: (2,102 x 2 + 1,052) / 4 = 1,314 steps x 0.49-0.54 min = 10.8-11.9 h on one
  T4, the same wall time as the four-copy retrain (four T4s at once). It saves ~12 GPU-h, not time, and GPU-h are not
  short (acc2 29.3, main 19, acc3 8 h; reset Sat 14 Nov 07:00 GMT+7). Faster only with a shorter run (one main pass
  + side, 789 steps, ~6.5-7 h), which is a second untested change; the code adds 1-1.5 h before any push.
- The all-data version has no validation (it saw the 386); public differences under ~2.5 points can be luck. A
  proper check needs a 75 % twin (e1+e1s2 frozen + new LoRA, vs m1+m2 71.57), another ~6-10 h on a second GPU; at
  ±3.5-3.9 points it catches a clear failure but cannot tell "matches" from "2 points worse". Done properly (twin
  plus two averaged new copies) it costs about what the retrain costs.
- Our only other shortcut to the side task (weight arithmetic) lost 3.94 public points.

Verdict: NOT RUN. Expected gain against the four-copy retrain zero or negative, no time saved, weak detectability.
Recommendation unchanged: four all-data side-task copies (seeds 2026-2029, m1/m2 recipe) on acc2, then one public
run averaging them; final-soup3 (69.00) stays the fallback. Pushed by about 12:00 GMT+7, the file is ready about
00:30 GMT+7 on 10 Nov.

### Four all-data side-task copies pushed on acc2 (9 Nov 2026, 11:32 GMT+7)

The user said go ("do full training as your idea"). Recipe = m1/m2 (`notes_aux_folds.json`) without `--holdout-file`,
all 2,102 conversations, `--notes-aux package-v2` (1,052 side examples), `--max-hours 11.2` (planned 1,314 steps at
0.49-0.54 min = 10.8-11.9 h; if the cap comes first the learning rate still reaches zero at it), seeds 2026-2029.
Plans `scripts/plans/aux_full_a.json` (s2026 GPU0, s2027 GPU1) and `aux_full_b.json` (s2028, s2029), checked by script
against m1/m2: identical apart from out, holdout, max-hours and seed.
- Before the push: 80 tests pass; `dangvudinh/lifemate-code` versioned 11:30 (BUILD "9 Nov all-data side-task copies"),
  downloaded and diffed against `src/lifemate`: identical apart from BUILD.txt, `notes_v2.jsonl` same bytes.
  `dangvudinh/lifemate-asr-exp7` holds `medium_train.json` (608,694 bytes, = local and main's copy).
- Pushed 11:32 GMT+7, both RUNNING:
  `python scripts/kg.py --account acc2 push --hours 12 --dataset dangvudinh/lifemate-asr-exp7 aux-full-a jobs -- --plan "$(tr -d '\n' < scripts/plans/aux_full_a.json)" --deadline-hours 11.7`
  and the same with `aux-full-b` / `aux_full_b.json`. acc2 quota before: 29.28 h left (reset 14 Nov 07:00 GMT+7).
- Expected end about 22:30-23:00 GMT+7 (jobs deadline 23:15 at the latest).
- Next, as soon as both are COMPLETE: public run on acc2 with the mean of the four adapters, plan
  `scripts/plans/public_aux4.json` (= `public_aux.json` with the four adapters; avg5 speech, `--denoise --lookup 10`,
  two shards), transcripts in the new private dataset `dangvudinh/lifemate-avg5-public` (245,979 bytes, = local):
  `python scripts/kg.py --account acc2 push --hours 1.5 --from-kernel dangvudinh/lifemate-aux-full-a --from-kernel dangvudinh/lifemate-aux-full-b --dataset dangvudinh/lifemate-avg5-public public-aux4 jobs -- --plan "$(tr -d '\n' < scripts/plans/public_aux4.json)" --deadline-hours 1.3`
  Then collect, merge the two shards, check 634 rows, and hand the file to the user. Expected public about 71-72
  (final-soup3 69.00 + the side task's +2.54 on public); final-soup3 stays the fallback. Ledger 0015_aux-full4.

## Can any model reach the 80-99 public scores? (9 Nov 2026, the user's question)

Answer given: 95-99 no; 80-90 only for an exceptional rule-abiding team; best rule-abiding private scores most likely
70-80. Evidence:
- Final-round rules (description.md): system < 6B parameters, LLM < 5B, 16K context, 30 s per sample on one A30,
  offline, no external models at inference, no labelling of public/private test, no reading `state.json`. The public
  board takes an uploaded file and is "for reference only".
- Scoring: wrong state hash (any wrong number, time, ID, count, order) = 0 for the sample.
- Hearing: validation by wrong words in the final transcript, A/B/C: perfect 92.6/88.1/62.6, 1-2 wrong 82.6/79.7/60.4,
  3+ wrong 32.3/43.0/54.7 (research_report.md section 3, 65.34-era model).
- Perfect-hearing estimate for the current side-task model on the public mix (24/32/44): A ~96 (capped), B ~93
  (88.1 + 4.99), C ~66 (62.6 + 3.42) -> ~81; the word-perfect subset is easier, so roughly 78-80. Hand transcription
  of the 634 public clips alone explains scores around 80.
- Label-noise floor ~1-2 % (research_report.md section 8), so 98-99 sits at the ceiling of what inputs can predict.
- 96-99 appeared on 31 Oct, five days after data release, with a pack at 96.5-96.7; the only published rule-abiding
  pipeline (Neeze/lifemate-zac2026) scores 49 public. A fresh web search (9 Nov) found no newer public pipeline.
- Rough legit ceiling: A/B hearing-limited ~85-88 with ~5 % WER, C ~70-75 with RL on the simulator -> ~80 for an
  exceptional team; typical strong teams 70-76.
Recommendation: no public-board chasing; finish the aux-full4 model, then the Docker package (30 s limit, offline).

## Validation score by number of gold calls (9 Nov 2026, the user's question)

The best public file (0011_final-soup3, 69.00) trained on all rows, holdout included, so it has no honest validation
score. Stand-in: its validation twin 0008 (same recipe, 75 % data, two-copy soup + avg5 speech; val 66.71, public
65.07), with the side-task pair 0012 (val 71.57, tonight's recipe) beside it. 386 holdout samples.

| gold calls | n | share | 0008 score | perfect | zero | fewer calls than gold | points lost (of 33.3) | 0012 score |
|---|---|---|---|---|---|---|---|---|
| 0 | 15 | 4 % | 93.3 | 93 % | 7 % | 0 % | 0.3 | 100.0 |
| 1 | 86 | 22 % | 78.7 | 78 % | 21 % | 1 % | 4.7 | 81.0 |
| 2 | 125 | 32 % | 59.6 | 51 % | 32 % | 7 % | 13.1 | 64.2 |
| 3 | 98 | 25 % | 67.3 | 57 % | 27 % | 14 % | 8.3 | 72.2 |
| 4 | 38 | 10 % | 63.5 | 50 % | 29 % | 21 % | 3.6 | 67.7 |
| 5+ | 24 | 6 % | 47.3 | 33 % | 50 % | 25 % | 3.3 | 61.6 |

- Zeros (0008): 92 wrong state hash, 16 right state but no matched call.
- The 2-call dip is a mix effect: 79 of the 125 are batch C (C 2-call 54.0), and 21 are read-then-ask (53.2).
  Within batch B the score falls with length: 87.9 / 67.8 / 66.5 / 57.0 for 1-4 calls; batch C 71.6 / 54.0 / 57.3 /
  50.5, and 13.9 on 6 samples with 5+.
- Stopping early grows with length: fewer calls than gold in 7 / 14 / 21 / 25 % of 2 / 3 / 4 / 5+ samples.
- Side task gains in every bucket; the largest is 5+ (+14.3), but that is 24 samples (about 3.4 samples' worth).
Reproduce: `python scripts/score_by_calls.py twin=outputs/harm-check5/avg5_eval aux=outputs/notes-aux/aux_eval`.

## Research: optimisation methods for multi-step tool calling, and which fits LifeMate (9 Nov 2026, 14:00 GMT+7)

### Our failures first (validation, side-task pair 0012, 71.57; `scripts/first_error.py`)

144 imperfect of 386 samples, 28.4 points lost. First divergence from the gold path (official call matching, in order):

| first divergence | samples | points lost | heard ok (<= 2 wrong words in the restated request) |
|---|---|---|---|
| wrong argument in a write (free text 18, missing/extra arg 9, date/time 7, number 4, id 4, ...) | 50 | 8.9 | 27 |
| wrong argument in a read (missing/extra arg 17, name 12, ...) | 38 | 7.7 | 17 |
| different tool | 23 | 5.4 | 8 |
| flow: no call 5, acted instead of asking 5, skipped 6, inserted 5, asked instead of acting 4, stopped early 4, extra after finishing 3 | 32 | 6.3 | 18 |

- 112 of 144 (22.3 of 28.4 points, 79 %) go wrong at one call while the history so far is right; about half of those
  (52) have a near-perfect restated request, so they are decision errors, not hearing errors.
- Recovery is rare to need: 61 first off-path calls are reads, 12 came back empty or failed, 1 of those recovered.
  The automatic retry of empty contact searches already gained only +0.08 to +0.34 (Wave 1).
- Typical decision errors: gold lists all contacts (`contacts.search {}`) where the model searches by the spoken name
  (3 of 3 examples in "read: missing/extra arg"); chained time arithmetic (reminder 15 min before a pickup that is
  30 min before the appointment: 15:00 for 15:15; "tối mai bảy giờ" as 07:00); Central-dialect misreads; plan choice.
- "Heard ok" uses <= 2 word errors because fillers count (nha/nhé, giùm/dùm, 5/năm): only 78 of 242 perfect samples
  have 0 word errors.

### Methods (web research, 9 Nov)

| family | examples | what it fixes | fit for LifeMate |
|---|---|---|---|
| SFT on gold trajectories (+ masking, side tasks) | ours; Hammer function masking; distilling step-by-step | the base | in use; side task was our biggest gain (+4.85 val) |
| synthetic multi-turn data | APIGen-MT / xLAM-2 (3B: 38.2 on tau-bench) | coverage of tools and dialogues | `--synth package` already; no gap found in the failures |
| rejection-sampling fine-tuning, expert iteration | RFT (2504.13145), SWE-smith, JOSH (+74 % on ToolWOZ, 8B) | missing gold trajectories | we have gold for every sample: little new information |
| on-policy corrections / DAgger / splicing | OEC (2512.14895, SWE), DAgger for agents (2605.12913, 4B/8B SWE), Agent-R (+5.59 %) | compounding errors after a first mistake | small pool here (flow 6.3 points; 12 empty reads, 1 recovery) |
| step-level preference at critical steps | ETO, IPR (SFT term matters most), CSO (2602.03412: +37 % / +26 % relative vs SFT on deep-search; 16 % of steps supervised) | the wrong decision at the exact step | best match: 79 % of our lost points start at one call; gold + simulator give the critical step and the verified alternative for free |
| RL with verifiable rewards | ToolRL (2504.13958: GRPO beats SFT on held-out benchmarks from 4k samples), multi-turn GRPO (2507.05065; NeurIPS 2026: 2B 4.3 -> 58.7 % from a weak SFT) | everything, in principle | CacheRL (2606.14179): 4B multi-turn tool calling, RL on a strong SFT gives +0.023 reward, "stability, not gains"; rollouts too slow on T4 for 7 days |
| test-time search / voting | self-consistency, best-of-N, beam search (JOSH) | variance in single decisions | one ToolEnv per sample with every call logged, and deterministic decoding: only step-level voting across greedy model copies is legal; soup already captures most of it |

### Recommendation (awaiting the user's go)

Critical-step preference training (step DPO, CSO-style, with gold as the verified alternative): pairs at the first
divergence (prefix = gold history, chosen = gold call, rejected = the model's own call), from cross-fitted fold models
so the mistakes are genuine; DPO loss plus an SFT term on chosen; a small LoRA on top of the soup.
- Gain: +1 to +3 on validation expected, could be 0 (addressable pool about 16 points: 52 decision errors + flow).
- Time: about 3 days; about 25 GPU hours (3 fold models with `--max-hours` near 7, rollouts on their held-out folds,
  DPO runs, one validation run, then DPO on the aux-full4 soup and one public run).
- Detectability: >= +3.5 is clear on validation; +1 to +3 sits in the paired noise, so a rule fixed in advance
  (>= +1.0, neither half down by more than 1.0, no new format errors) plus one public check decides.
- Risk: DPO can damage formats (as negative weights did); guarded by the SFT term and the format check.

### Step-preference plan, part 1: fold models on the new accounts (9 Nov 2026, from 14:20 GMT+7)

The user added acc4 (bach7904) and acc5 (dngnguyc); both passed a GPU test job (2x T4, internet, 30 h each). acc5's
first test sat QUEUED; deleted with `kg.py --account acc5 cli kernels delete -y` and re-pushed as `gpu-check2`.

User's question: side task and the step training in one model, or two models averaged? Answer: one model, in sequence
(the preference stage starts from the side-task soup); averaging the soup with its own preference-trained version is
kept as a strength dial (for example 50/50), tested on validation without new training.

- Folds: `scripts/make_dpo_folds.py` -> `src/lifemate/folds_dpo.json`, the 1,159 samples outside the validation set in
  3 folds (387/386/386, stratified by batch and call count, seed 2026); `data.id_set("fold:K")` reads them, so
  `train --holdout-file fold:K` and `infer --ids-file fold:K` work unchanged.
- `train --drop-held-notes`: the notes file has notes for every fold (they are training samples of the final model),
  and `load_notes` refuses held-out notes by default (the validation guard, kept). With the flag, fold K's notes are
  dropped and counted in the log. Tests: `tests/test_dpo_folds.py` (3 new); full suite 83 passed.
- Plans `scripts/plans/dpo_fold{1,2,3}.json`: per GPU, train the side-task recipe of aux-full without fold K
  (`--max-hours 9.5`, seeds 2026 / 2027), run it on fold K (avg5 out-of-fold transcripts, `--lookup 10`), wait for the
  other seed, then run the two-seed average on half of fold K each. Three readings per fold for the pairs.
- `scripts/build_pairs.py`: pairs at the first wrong step (prefix = gold history, chosen = gold step, rejected = the
  run's step; DONE for stopping early or an extra call). Kept only for real mistakes (the rejected call matches no
  gold call), heard ok (<= 2 word errors after dropping fillers), not free-text-only. On the two existing validation
  runs (aux 0012 + twin 0008): 772 rows, 302 imperfect -> 92 pairs from 82 samples (53 free-text-only, 113 misheard,
  19 no clean mistake, 25 duplicates).
- `src/lifemate/dpo.py` (step-preference trainer, written while the fold models wait): merges the soup into the base
  (the reference), adds a fresh LoRA r16 on train.py's modules (the policy), rebuilds each pair as the agent loop fed
  it (run's transcripts and restated request, gold history up to the step), scores only the tokens after the part
  both sides share (the restated request is never a target), loss = DPO (beta 0.1) + SFT on the chosen tokens
  (weight 1.0), reference log-probs cached once with the LoRA off, lr 2e-5 cosine, 2 epochs, grad-accum 8. Result =
  one more adapter: `infer --adapter soup...,dpo --adapter-weights 1/n,...,w` (w = 0.5 is the 50/50 dial).
  Tests `tests/test_dpo.py` (4, tiny random Qwen3.5 on CPU): pair layout at step 0 and later, reference = policy at
  the start (DPO = log 2), and 15 steps raise the chosen step and the margin.
- acc4 got the full data (1.1 GB, about 0.5 MB/s upload). acc5 gets a slim `lifemate-data` without audio (39 MB,
  `data/slim`, hard links): the fold models read text transcripts only.
- Pushed 14:47-14:50 GMT+7, all RUNNING: `bach7904/lifemate-dpo-fold1`, `-fold2` (acc4), `dngnguyc/lifemate-dpo-fold3`
  (acc5), each `kg.py --account <acc> push --hours 11.5 --dataset <owner>/lifemate-asr-text dpo-fold<K> jobs --
  --plan "$(tr -d '\n' < scripts/plans/dpo_fold<K>.json)" --deadline-hours 11.2`. Expected end about 01:30-02:00 Tue.
  acc4's full data upload stalled at 0.66 of 1.1 GB (no bytes for 80 s), was stopped, and replaced by the slim data.
- **Keep rule for the step-preference test, fixed now (before any result):** validation model = the m1+m2 pair
  (0012, 71.57) + the step-preference adapter trained only on fold 1-3 pairs (`--exclude splits`), weight 1.0 first.
  KEEP if the validation mean is >= 72.57 (+1.0), neither half (random, held-out apps) is lower than 0012's by more
  than 1.0, and there are no more invalid calls or broken asks than 0012 has. Only if weight 1.0 fails on format or a
  half, weight 0.5 is tested once under the same rule. Paired bootstrap as in `compare_aux.py`.
- Known, accepted leak path: fold-K models trained on the validation samples too, and their wrong calls on folds 1-3
  are the rejected sides. No validation label enters a pair (prompts, gold and wrong calls are all fold 1-3); the only
  channel is which fold 1-3 samples a fold model gets wrong, which carries no validation answer.
- 15:00 GMT+7 checks. Fold sessions started cleanly: 2x T4 each; notes dropped 349 / 352 / 354 (sum 1,055 = all
  notes), kept 706 / 703 / 701; 1,158-1,159 training samples + 564 synthetic; 1,034-1,036 planned steps at about
  0.49 min/step, so training ends before the 9.5 h cap (~23:30) and the fold runs finish ~00:30 Tue.
  aux-full-a/-b (acc2) are healthy: step 380 and 360 of 1,314 after ~199 min (0.525 min/step, loss 0.7 -> ~0.28),
  so the 11.2 h cap ends them at ~1,280 steps around 22:50-23:00.
- aux-full-a/-b: scripts ended ~23:00 (training stopped at the 11.2 h cap: s2026 1,296 steps / 1.97 epochs, s2027
  1,287 / 1.96, s2028 1,191 / 1.81, s2029 1,230 / 1.87); the website showed the versions cancelled after the 12 h
  limit (23:32) while the API still said RUNNING; by 02:09 the API reported both COMPLETE (outputs saved). All four adapters were downloaded at 23:28 to
  `outputs/aux-full/{a,b}/s20xx` and uploaded as `dangvudinh/lifemate-aux4-adapters` (ready 23:41, sizes checked).
  Lesson: give the session limit at least 30 min above the training cap.
- 23:43 pushed `dangvudinh/lifemate-public-aux4` (`--hours 2 --dataset dangvudinh/lifemate-aux4-adapters --dataset
  dangvudinh/lifemate-avg5-public`, plan `public_aux4.json`, `--deadline-hours 1.6`); queued until the old sessions
  cleared, RUNNING 23:44, both shards found all four adapters.
- 10 Nov 00:06: `dpo-fold1` (acc4) and `dpo-fold3` (acc5) ended ERROR. Training fine on all four models (1,034-1,036
  steps, 2.0 epochs, ~530 min). Cause = plan bug: the per-model fold runs (`infer ... --ids-file fold:K`) had no
  `--shard/--shards`, so infer started two workers on the one GPU the job owns; one worker finished its half, the
  other ran out of memory (exit 1), and the two-model average step was skipped. Net result per fold: model a ran on
  one half and model b on the other, so every fold sample still has one out-of-fold run: fold 1 387/387 (score 69.45),
  fold 3 386/386 (69.13). fold2 (still running) will end the same way. Outputs in `outputs/dpo-fold{1,3}`.
- `lifemate-public-aux4` COMPLETE 00:16 10 Nov (29.7 / 29.9 min per shard, exit 0). Merged in final-soup3's id order:
  `outputs/public-aux4/submission_public_aux4.jsonl`, 634 rows, 0 format errors, 38 empty-call rows (final-soup3 38,
  public-aux 37); final state equal to final-soup3 on 520 rows, to public-aux (m1+m2) on 521. Handed to the user for
  upload. Reference public scores: final-soup3 69.00, m1+m2 67.61.
- **aux-full4 public score: 68.71** (user upload, 10 Nov 2026): -0.29 vs final-soup3 (69.00), +1.10 vs m1+m2 (67.61).
  The two files differ in final state on 114 of 634 rows; a 0.29 gap is far inside the noise of that comparison
  (rough paired SE about 1 point), so public calls it a tie. Validation (0012 vs 0008, paired, +4.85) is the only
  evidence that separates the recipes, and it favours the side task. Decision: aux-full4 stays the base for the
  step-preference stage; final-soup3 stays the best public file.

### Step-preference validation run (10 Nov 2026, written before it runs)

- Fold sessions: all three ended ERROR after training (plan bug, above); fold 2 386/386 covered (67.28). Pairs from
  the six per-model fold runs: `scripts/build_pairs.py --exclude splits` -> `outputs/pairs/pairs_folds.jsonl`, **231
  pairs from 231 samples** (fold 1 66, fold 2 78, fold 3 87; 449 imperfect rows, 116 misheard, 58 free-text only, 44
  no clean mistake). Kinds: wrong arguments 119, wrong tool 63, acted instead of asking 23, stopped early 13, extra
  call 7, asked instead of acting 6. Step of the first mistake: 0: 122, 1: 62, 2: 28, 3: 17, 4: 2.
- `dpo.py` fixes found by new CPU tests before any GPU run (90 tests pass):
  - backward ran outside the memory-efficient attention context, so checkpointing recomputed the layers with another
    kernel and raised CheckpointError on the first step; it now runs inside it, as `train.backward_loss` does
    (`tests/test_dpo.py::test_main_end_to_end_on_tiny_model`, `::test_pair_backward_matches_autograd`);
  - mixed-rank merge (r32 soup + r16 step adapter, weights 0.5/0.5/1.0) is exact
    (`tests/test_adapter_weights.py::test_mixed_ranks_soup_plus_step_adapter`);
  - the schedule decays by time when the cap comes first (as train.py).
- **Learning rate changed before the run.** 231 pairs x 2 epochs / grad-accum 8 = 58 steps. At peak 2e-5 the summed
  learning rate is ~6e-4; the side-task SFT runs did not move their loss in their first ~7e-4 (steps 1-20: 0.70 ->
  0.74), and moved it from ~2.6e-3 on (step 40: 0.53). So two arms run in parallel, one per GPU, same pairs, beta 0.1,
  SFT weight 1.0, r16, 2 epochs, cap 3.0 h: **A = peak 5e-5** (sum ~1.5e-3), **B = peak 1.5e-4** (sum ~4.4e-3).
  Each arm is then run on all 386 validation samples on its own GPU with the 0012 flags (`--transcripts
  auto:avg5_train.json --ids-file splits --budget-s 60 --denoise`, no lookup) and `--adapter m1,m2,dpo
  --adapter-weights 0.5,0.5,1.0`.
- **Keep rule, amended now for two arms:** the arm with the higher validation mean is judged; to pay for picking the
  better of two, its bar is **>= 73.07** (0012's 71.57 + 1.5, was + 1.0 for one arm); neither half (random, held-out
  apps) lower than 0012's by more than 1.0; no more invalid calls or broken asks than 0012. Paired bootstrap as in
  `compare_aux.py`. If neither arm passes, the step-preference stage is dropped (no third try on validation).
- Pushed 00:41 GMT+7 10 Nov, RUNNING: `python scripts/kg.py --account main push --hours 5.5 --from-kernel
  tranbadat/lifemate-notes-aux --dataset tranbadat/lifemate-asr-text --dataset tranbadat/lifemate-pairs dpo-val jobs --
  --plan "$(tr -d '\n' < scripts/plans/dpo_val.json)" --deadline-hours 5.2`. Code `tranbadat/lifemate-code` versioned
  just before (dpo.py fixes), pairs in `tranbadat/lifemate-pairs`; main's `avg5_train.json` = 608,779 bytes, the size
  the fold runs used. Each GPU: train its arm (cap 3.0 h), then all 386 validation samples with `--shard 0 --shards 1`
  (one worker on the job's own GPU: the missing flag is what broke the fold runs' second step).
- **01:35 GMT+7: first session stopped (notebook deleted) after 10 training steps and restarted as
  `tranbadat/lifemate-dpo-val2` at 01:37 (same command, new slug; no validation output existed).** Its
  training log showed (diagnostics only): reference pass 20.2 min (mean log-prob chosen -2.43, rejected -3.44, 229
  pairs, 2 longer than 3,700 tokens); steps 1-5 changed nothing (margin 0.0, both arms identical loss 0.9116: the fp16
  scaler skipped them while its scale fell from 2^16); at step 10 both arms moved the right way (1.5e-4: margin
  +0.003, rejected -0.033, chosen -0.003; 5e-5: +0.0007, -0.009); ~20 s per pair. But the time-based decay counted
  the reference pass (lr at step 10 already 1.27e-4 of 1.5e-4), so the summed learning rate would have been ~21 x
  peak: ~1e-3 for 5e-5 (where the SFT runs had not moved) and ~3e-3 for 1.5e-4. A null result would not have told
  "method fails" from "under-trained", and there is no third try.
  Fixes: scaler starts at 2^11; the decay runs over training time only (budget = cap minus the setup); cap 3.4 h.
  **New arms: A = 1.5e-4 (sum ~4.4e-3), B = 3e-4 (sum ~8.7e-3).** Keep rule unchanged: the better arm needs >=
  73.07, halves within -1.0 of 0012, no new format errors; if neither passes, the stage is dropped.
  `dpo.py` rows now also log `skipped_steps` and `scale`.
- Decision script, fixed before results: `scripts/compare_dpo.py <arm evals> --baseline outputs/notes-aux/aux_eval`.
  "Invalid calls" = total `repairs` (a generated call the validator rejected; 0012: 7); "broken asks" = samples that
  stopped other than done/asked (0012: 0). Paired bootstrap per `compare_notes.paired`, halves and batches A/B/C
  printed. Dry run on stand-ins reproduces 0008 vs 0012 = -4.85 (95 % -8.32 .. -1.43).
- dpo-val2 early rows (diagnostics): reference 17.4 / 17.7 min (same means, -2.43 / -3.44); step 5 (40 pairs): A
  1.5e-4: 2 skipped steps, scale 512, margin +0.0054, chosen -0.003, rejected -0.058; B 3e-4: 3 skipped, scale 256,
  margin +0.0096, chosen -0.024, rejected -0.120. ~2.6 min per step: training ends ~04:30, validation ~05:40.

### Step-preference validation: result (10 Nov 2026, 05:49 GMT+7) - DROPPED

`tranbadat/lifemate-dpo-val2` ended COMPLETE at 05:49. Both arms trained the full 58 steps (2 epochs over 229 pairs;
6 / 5 overflow-skipped steps; ~197 min) and evaluated all 386 validation samples (~50 min). Decision by
`scripts/compare_dpo.py` (rule fixed before the result), saved to `outputs/dpo-val2/decision.json`:

| | mean | vs 0012 (95 %) | random half | held-out apps | A / B / C | asked | repairs |
|---|---|---|---|---|---|---|---|
| 0012 (m1+m2) | 71.57 | | | | | 44 | 7 |
| A, lr 1.5e-4 | 59.38 | -12.18 (-16.02 .. -8.33) | -12.87 | -11.44 | -16.1 / -5.8 / -15.5 | 94 | 5 |
| B, lr 3e-4 | 45.42 | -26.15 (-30.66 .. -21.66) | -23.99 | -28.51 | -29.8 / -23.8 / -26.7 | 168 | 6 |

**Decision: DROP** (judged arm A fails the 73.07 bar and both half floors). Ledger 0016 / 0017, both discarded;
backlog #2 dropped.

Why (diagnostics on arm A; same request text as 0012 on 386 / 386, so the hearing side is identical):
- 61 samples went from acting (done) to asking; that alone costs 7.95 of the 12.18 points. Asks on samples whose
  gold has no ask call rose from 15 to 62, while asks on the 39 gold-ask samples rose only 29 -> 32.
- On the 281 samples where both acted, the new calls are worse too (-3.83 points); asked -> done +0.80, asked ->
  asked -1.21.
- Training rows: the margin grew mostly by pushing the rejected steps down (rejected -14 to -25 nats against the
  reference, chosen about +1). With the model's own confident call made unlikely, the next most likely first step was
  `sys.ask_missing_info`; the 23 "acted instead of asking" pairs (chosen = ask) point the same way. Doubling the
  learning rate doubled the damage, so a gentler arm would at best land between 0 and -12.
- Cost: ~14 GPU-hours on main (first session 1 h + 2 x 4.2 h, plus 3 fold sessions on acc4 / acc5 earlier).

What stays: the final model is the four all-data side-task copies (aux-full4, public 68.71; final-soup3 69.00 is the
best public file, the tie is within noise). The fold pairs (`outputs/pairs/`), `dpo.py` and its tests stay in the
repo as a recorded negative result; the uploads `tranbadat/lifemate-pairs-all` and `tranbadat/lifemate-aux4-adapters`
are not needed any more.

### Step-preference: why it failed, second look (10 Nov 2026)

Local analysis of `outputs/pairs/pairs_folds.jsonl`, the dpo-val2 training rows and the arm A / B validation details
(no new GPU run):
- The pairs are all exceptions. Each pair is a spot where the usual move was wrong, so the chosen side over-represents
  unusual moves: `sys.ask_missing_info` is chosen in 26 pairs and rejected in 6; 12 pairs choose `contacts.search {}`
  over `contacts.search {query: X}`. No pair shows the usual move being right, and the SFT term covers only the 229
  chosen steps. The model learned "the unusual move wins" as a general rule.
- The shift is global, not aimed at the rejected tools: of the 40 samples whose first call became an ask, 47 % had a
  first call that ever appears on a rejected side, against 49 % of all samples. Newly asked samples (61) had a 0012
  score of 0.57 (all: 0.72): ask took over where the soup was unsure. Only 6 of the 61 have an ask in gold.
- `contacts.search` with empty arguments: 2 (0012) -> 28 (A). This copies the 12 empty-search pairs onto every search,
  but it costs nothing (-0.11 points; the search is read-only). The cost: new asks 7.95 points, worse calls on the
  rest 4.35.
- Push-down, not pull-up: by the end the rejected steps fell 14-25 nats against the reference, the chosen steps rose
  ~1. DPO loss was still ~0.25-0.30 at step 58 with beta 0.1, so the push never stopped.
- The rejected calls were not the soup's own mistakes: they come from the fold models, while m1+m2 trained on those
  same 1,159 samples (reference sums: chosen -2.43, rejected -3.44, so the soup already preferred gold on average).
- Dose: -12.18 at lr 1.5e-4, -26.15 at 3e-4, about linear, with no sign of a positive region at lower strength.
- Ruled out: hearing (same request text 386 / 386), format (repairs 5 / 6 vs 7), trainer bugs (CPU tests; margin
  and pair accuracy moved as intended, 0.9 at the end).

### Step-preference: potential and data needs (10 Nov 2026, user asked to reassess rather than drop)

User (10 Nov): judge the method on its potential for tool choice and argument filling, not on days left; the user
says when to prepare the private submission. Analysis only, no GPU run. Scripts in the session scratchpad
(`pool.py`, hand labels of the 77 heard-ok errors); numbers below are on 0012 (`outputs/notes-aux/aux_eval`).

**Ceiling on validation.** 0012 loses 28.43 points: 14.57 on misheard requests (> 2 word errors after fillers,
out of reach for any LLM-side training), 13.86 on 77 heard-ok samples. Hand-labelled cause of the heard-ok losses:

| cause | n | points | fit for preference training |
|---|---|---|---|
| optional-argument / habit conventions | 24 | 3.19 | yes, if gold is consistent |
| arithmetic and date reasoning (minutes from times, "day before X", 19:00 vs 07:00) | 12 | 3.11 | no: teaches a value, not the computation |
| branches, several items, extra/missing step | 8 | 2.07 | partly |
| free-text wording (token F1 <= 0.6) | 15 | 1.67 | no: gold wording is idiosyncratic |
| no call at all | 4 | 1.04 | yes |
| wrong tool among look-alikes (topup vs transfer, get_rate vs convert) | 4 | 0.95 | yes |
| ask vs act | 5 | 0.85 | yes, balanced |
| info from context / history | 3 | 0.60 | partly |
| misheard word within 2 errors | 2 | 0.39 | no |

Fit for preference: about 8.7 points. Some conventions are inconsistent in gold itself (train, non-validation):
`calendar.create_event` has `end` in 15/25, `calendar.list_events` has a date in 15/85, `contacts.search` is empty
in 23/190, a kinship word is kept in the query 23 times and dropped 12 times; about 1.5 of the 8.7 points sit there.
Clean pool ~7 points; a method that fixes 25-50 % of it gives **+1.7 to +3.5 on validation**. Near-miss share (any
of 7 other validation runs perfect on the sample): 29 of 77 samples, 4.98 points; 48 samples (8.88) are wrong in
every run.

**Why 231 pairs could not reach it.**
- Coverage: the 231 fold pairs fall into 121 (tool, error) patterns, 87 of them seen once; 9 patterns have >= 5
  pairs. Of the 77 heard-ok validation errors, 8 (1.34 points) have a matching pattern with >= 5 pairs, 9 (2.03)
  with 1-4, 21 (3.78) share only the tool, 33 (6.17) are on tools that appear in no pair. The one pattern with real
  mass was "acted instead of asking" (23), which is what the model learned.
- Unseen apps: 21 heard-ok errors (4.65 points) are on apps missing from real training data (door_lock, fitness,
  learning, library, package_tracking, subscriptions); the held-out-app half loses 16.38 of the 28.43 points. Rollouts
  on real training samples cannot give pairs for them; at private time the 11 public-only apps play this role.
- Mix mismatch: fold pairs are 10 % "acted instead of asking" and 13 % missing/extra argument; 0012's own validation
  pairs (`pairs_holdout_aux`, 53) are 4 % and 26 %.
- One-sidedness (ask chosen 26 / rejected 6; empty search chosen 12 / rejected 0) and gold noise (above).

**Data v2 spec (what would have to change).**
1. More genuine pairs: the six fold adapters are local (`outputs/dpo-fold{1,2,3}/f{K}{a,b}/adapter`). Run each on
   its held-out fold with step probing (gold prefix up to every gold step, 2,635 steps in train instead of one first
   divergence per sample) and several samples per step (T ~0.8, 4 samples) besides greedy. Expected 4-6x the current
   yield, ~1,000-1,500 unique pairs (estimate, to be checked on the first run).
2. Unseen-app pairs: fresh instances from `scripts/make_synth_held.py` / `make_synth.py` (never trained on), rolled
   out the same way; keep argument-level pairs only. Our templates' habits differ from real gold:
   `learning.schedule_lesson` after `list_courses` real 4/9, synth 14/14; `reschedule_delivery` after `track` real
   3/5, synth 12/12; argument conventions mostly match (`fitness.get_activity` has a date: real 13/15, synth 20/21).
3. Mirror pairs from gold so no move is one-sided: ask rejected where gold acts (gold ask share at write/ask steps
   12.6 %), filled vs empty argument per tool, tool A vs B both ways.
4. Filters: heard ok; drop free-text-only; drop pairs whose only difference is an argument gold uses in 20-80 % of
   that tool's calls; drop number/date pairs that need arithmetic.
5. Amount: >= 5 genuine pairs (plus mirrors) for the patterns behind most validation errors; with 38 % singletons
   that is roughly 1,000-2,000 genuine + as many mirrors, 2,000-4,000 pairs.
6. Training: one stage, preference term inside the normal SFT run (all SFT samples every epoch, pairs ~10-20 % of
   batches, reference-free odds-ratio / length-normalised loss), so every ordinary decision keeps its anchor and the
   reference is not a model that memorised the pair samples.

### Step-preference data v2, part 1: step probing (10 Nov 2026, written before it runs)

User (10 Nov): continue the step-preference work; time is not a reason to stop.

- `src/lifemate/probe.py` (new): for each sample, the prompt is fed once; at every gold step (gold history, the
  model's own greedy restated request in the first think block, gold results) the model answers greedily and
  `--samples` times with sampling (T 0.8, top-p 0.95, seeded per sample and step); then the gold step is fed with its
  log-prob measured (lp_gold) and the next prefix follows. After the last gold call the gold answer is the closing
  reply. Answers start from a copy of the cache (snapshot/restore, as in prompt lookup), so they all see the same
  prefix. One row per (sample, step) in `probe.{shard}.jsonl`; a restart continues after the last finished sample.
- Tests `tests/test_probe.py` (8, tiny random Qwen3.5 on CPU): greedy answers equal an uncached recompute after a
  sampled answer (restore is exact on the hybrid cache), lp_gold equals the uncached log-prob, the fed prefix at the
  last step equals `dpo.encode_pair`'s chosen sequence, seeded sampling repeats, builder kinds and filters.
- Found by the tests: `build_pairs.py` stored the restated request with a trailing newline, so `dpo.py`'s first
  think block read `text\n\n</think>` (one newline more than the model writes). `encode_pair` now strips it. It touched
  every v1 pair's shared prefix; not the cause of the -12 (the push came from the pairs), but fixed.
- `scripts/probe_pairs.py` (new): pairs from probe rows. Real mistakes only (no gold call matched; a later gold call
  = another order, skipped; an earlier one = repeat, kept; DONE while calls remain; a call after the last one); heard
  ok; not free-text only; new filters: gold noise (only an optional argument's presence differs and gold uses it in
  20-80 % of that tool's calls) and values (only number/date arguments differ; `--keep-values` keeps them). Each pair
  records `n_wrong` of `n_answers`, greedy or not, lp_gold, lp_rejected. Mirrors (`--mirror-ratio`, default 1): for
  each chosen = ask pair, a pair where gold writes with an id and rejected = asking for it; for each pair whose chosen
  side omits an argument, a pair at a gold call of that tool that has it, rejected = without it. The summary prints the
  chosen/rejected balance per move and the pattern counts.
- Plans `scripts/plans/probe_fold{1,2,3}.json`: per fold, model a on GPU 0 and model b on GPU 1, each on the whole
  fold (386-387 samples; the dpo-fold runs gave each model half a fold), avg5 transcripts, 4 samples per step,
  `--max-hours 8.5`. Accounts: fold 1 acc4 (bach7904), fold 2 main, fold 3 acc5 (dngnguyc); each gets the fold's two
  adapters as `<owner>/lifemate-fold<K>-adapters` and a fresh code version; `push --hours 9.5 --dataset
  <owner>/lifemate-asr-text --dataset <owner>/lifemate-fold<K>-adapters probe-fold<K> jobs -- --plan ...
  --deadline-hours 9.0`. Estimate ~45 s per sample (~800 decoded tokens), ~5 h per session.
- **Check of the data, fixed now (before results):** the data stage is worth a training run if, after filters and
  mirrors, (1) there are >= 1,000 genuine pairs, (2) the patterns behind the 77 heard-ok validation errors of 0012
  have >= 5 pairs for errors worth >= 3 of the 13.86 points (it was 1.34 with v1), and (3) no move is one-sided by more
  than 2:1 after mirroring. If (1) or (2) fails: add fresh synthetic samples for the unseen apps and more samples per
  step before any training.

### Step-preference data v2, part 2: pairs inside SFT (10 Nov 2026, code only)

Full-sequence pairs would double each training run (two ~3k-token sequences per pair; the linear-attention layers
cannot share a prefix between two tails in one pass), and the runs already stop at the 9.5 h cap near 1.9 epochs.
Instead each pair is attached to its own training conversation: at gold step t the prefix is gold, so the gold
step's tokens are already SFT targets; the wrong step shares them up to the first token where they part. The logits
there are computed anyway, so `train --pairs FILE --pair-weight W` adds
`W * sum w * -log sigmoid(z_gold - z_wrong) / sum w` per conversation at no extra cost (`src/lifemate/contrast.py`,
`train.backward_loss`). Every other token keeps its SFT target as the anchor, there is no reference model, and the
sigmoid stops pushing once the wrong token no longer competes (a few logits), unlike the 14-25 nat push of dpo-val2.
Positions are found from the end of the conversation (the tail turns are encoded exactly as `_encode_once` does,
with the conversation's own renaming), checked against the tokens, and a pair whose chosen side is not that step's gold
is skipped, never misplaced. Pairs of held-out samples are refused. Pairs draw no random numbers, so the encoded data
is the same as without them. The log rows add pair_margin / pair_right / pairs_seen; `pairs_attached.json` counts
attached and skipped. Tests `tests/test_contrast.py` (3): positions at the first differing gold token for an omitted
argument, ask vs act and an extra call; renamed conversations; weight 0 equals plain SFT; 12 steps widen the margin.
Suite: 102 passed.
- Pushed (10 Nov, GMT+7): `bach7904/lifemate-probe-fold1` 11:15, `tranbadat/lifemate-probe-fold2` and
  `dngnguyc/lifemate-probe-fold3` ~11:22, all RUNNING. The first launch ran the three code uploads in parallel; they
  share the staging folder `data/kaggle_stage/lifemate-code`, so main hit FileExistsError and acc5 got 403 (the
  metadata then named another account's dataset). Code was uploaded again one account at a time before the pushes.
  Lesson: never run two `kg.py code`/`upload` of the same slug at once. Adapter uploads took ~75-85 min (1.4 GB at
  0.1-0.25 MB/s); the adapters are fp32 (215 MB zipped each).
- Fold 1 done 14:55 GMT+7 (`bach7904/lifemate-probe-fold1`, both shards exit 0, 216.5 / 217.2 min; 387 samples,
  1,262 steps each, 6,310 answers each, 1 malformed, none cut at 256 tokens). Sanity: the greedy first step and
  restated request equal the earlier full eval runs (`outputs/dpo-fold1/f1{a,b}_eval`) on 191/194 and 187/193 samples.
  Early pairs from fold 1 alone (`outputs/pairs/pairs_v2_fold1.jsonl`): 2,061 mistakes; dropped 1,001 misheard,
  223 free text only, 45 values, 8 gold noise, 461 duplicates merged; **323 genuine + 44 mirror pairs**, 149 samples,
  122 patterns (17 with >= 5 pairs). Coverage of 0012 heard-ok errors: >= 5 pairs 1.99 pts, 1-4 pairs 1.30, tool in
  pairs but another error 3.98, tool in no pair 6.10. Balance: ask 25:35, DONE 28:10 (one-sided), contacts.search
  query 12:4. Projection for three folds: ~970 genuine pairs (bar 1,000) and >= 3 pts coverage only if the 1-4-pair
  patterns reach 5; DONE balance needs mirrors. Final check waits for folds 2 and 3.

### Step-preference data v2, part 3: data check and validation run (10 Nov 2026, ~15:15 GMT+7, written before it runs)

- Folds 2 and 3 done (`tranbadat/lifemate-probe-fold2` 220.3 / 223.2 min, `dngnguyc/lifemate-probe-fold3` 220.4 / 220.9
  min, all exit 0, every sample probed, none stopped by time).
- `probe_pairs.py` on all six runs: 37,940 answers, 6,226 mistakes; dropped 2,446 misheard, 654 free text only, 183
  values, 111 gold noise, 1,748 duplicates merged; **1,084 genuine pairs**, 471 samples, 266 patterns (58 with >= 5,
  117 singletons). Kinds: wrong arguments 428, wrong tool 359, acted instead of asking 117, extra call after finishing
  99, asked instead of acting 45, stopped early 34, repeat 2.
- **Check (3) failed as first built, and the cause was the mirror code:** it added one mirror per ask / omitted-argument
  pair even where genuine pairs already pushed the other way (contacts.search query 21:14 became 35:14), and had no
  mirror for DONE (99 chosen : 34 rejected). Fixed before any training (the 2:1 bar unchanged): mirrors now fill only
  each move's shortfall, a new "keep going" mirror (rejected = DONE at a later gold call) balances DONE, mirror steps
  are taken least-sure first (lowest lp_gold: a pair on a step the model already gets right gives ~0 gradient), and a
  move that cannot be mirrored (an argument present on the chosen side more often: the rejected side would need a
  value) is capped by pair weight to 2:1, repeated until stable (pairs that swap two arguments carry two moves);
  weight 0 = left out. Coverage is counted on kept pairs only.
- Result `outputs/pairs/pairs_v2.jsonl` (1,240 pairs: 1,063 genuine + 177 mirrors; 37 down-weighted, 25 at weight 0
  left out): ask 132:131, DONE 99:99, list_events date_from/date_to 17:19, contacts.search query 21:14; worst weighted
  ratio 2.0. **Check: (1) 1,063 >= 1,000 pass; (2) coverage 3.12 >= 3 pass (16 samples; 1-4 pairs 1.26 more); (3) 2.0
  <= 2:1 pass.** Attach check with the real Qwen3.5 tokenizer and the 0012 encoding (tool drop 0.5, label history,
  denoise, with and without made-up names): 1,222 of 1,240 attached, 0 skipped, 18 in 10 conversations over 3,700
  tokens.
- **Run:** `scripts/plans/pairs_val.json` = `notes_aux_folds.json` (0012: m1 seed 2026, m2 seed 2027, holdout splits,
  side task package-v2, same flags) plus `--pairs auto:pairs_v2.jsonl --pair-weight 0.5` on both trainings; validation
  of the m1+m2 soup on the 386 samples (avg5 speech, plain decoder, as 0012) into `pairs_eval`. acc5 (dngnguyc, 17.2 h
  left): fresh `lifemate-code`, new `dngnguyc/lifemate-pairs-v2`, existing `lifemate-asr-text`;
  `push --hours 12 ... --deadline-hours 11.6`.
- **Keep rule, fixed now (one arm):** `python scripts/compare_dpo.py outputs/pairs-val/pairs_eval --bar 72.57` (0012's
  71.57 + 1.0, as for one arm before): mean >= 72.57, neither half (random, held-out apps) below 0012's by more than
  1.0, no more repairs (7) or abnormal stops (0) than 0012. Diagnostics, not part of the rule: the 16 covered samples,
  asks (0012: 44), and the training log's pair margin. KEEP = the pairs join the recipe for the next all-data models;
  DROP = pairs-inside-SFT at weight 0.5 closed on this data (a larger data set would be a new proposal).
- Caveat: the same seeds as 0012 do not give the same run (the contrast changes every update after the first pair),
  so seed noise of a two-copy soup is inside the difference; the +1.0 bar is the margin for it.
- Launch: `dngnguyc/lifemate-pairs-val` and `-val2` sat QUEUED on acc5 and were deleted; a retry loop (delete, push
  under the next slug, 5 min each) got `dngnguyc/lifemate-pairs-val3` RUNNING at 15:27 GMT+7 on its first try. Same
  plan, code and pairs. Expected: training ~10 h, validation ~30 min, result ~02:00-02:30 GMT+7 11 Nov; then
  `kg.py --account acc5 collect pairs-val3` and the rule above on `outputs/pairs-val3/pairs_eval`.
- **15:45 GMT+7, the user's decision: validation run cancelled, all-data training instead, judged on public by the
  user's upload.** Reason given: a kept validation result would need a second ~12 h all-data training. `pairs-val3`
  deleted after ~18 min (no output). The keep rule above is therefore not applied (no validation run).
- **Pushed 15:52, RUNNING:** `dngnguyc/lifemate-pairs-full` (acc5, `--hours 12 --dataset dngnguyc/lifemate-asr-text
  --dataset dngnguyc/lifemate-pairs-v2`, `--deadline-hours 11.7`), plan `scripts/plans/pairs_full.json` =
  `aux_full_a.json` (all data, s2026 GPU0 / s2027 GPU1, side task package-v2, `--max-hours 11.2`) plus `--pairs
  auto:pairs_v2.jsonl --pair-weight 0.5`, outputs `s2026p`, `s2027p`. Same code build as pairs-val3 (acc5
  `lifemate-code`, 10 Nov ~15:15). Pairs exist only for non-validation samples (the 386 validation samples train
  with SFT alone).
- Chained (background watcher): when COMPLETE, push `public-pairs2` on acc5 (`--from-kernel
  dngnguyc/lifemate-pairs-full --dataset dngnguyc/lifemate-asr-text`, plan `public_pairs2.json` = `public_aux4.json`
  settings with the two new adapters: avg5 speech, `--denoise --lookup 10`, two shards). Expected: training ends
  ~03:30 11 Nov, public file ~04:45. Note for reading the score: two copies, while aux-full4 (68.71) averages four;
  a matching two-copy no-pairs public run was offered and declined by the user.

## Hearing analysis and ASR plan (10 Nov 2026, ~16:00-17:00 GMT+7, analysis only, no GPU)

User (10 Nov): design an ASR improvement while the pairs run trains; written to `ASR_IMPROVEMENT_PLAN.md` (repo
root, plain language). Scripts `scripts/hearing_analysis/*.py` (row dumps git-ignored). Numbers on 0012
(`outputs/notes-aux/aux_eval`), key word = token of a gold argument value, a number word or a time word
(`asr_eval.normal_tokens`, fillers dropped):
- By the restated request vs gold: exact 146 (mean 87.0, lost 4.92), only non-key words wrong 164 (70.4, 12.60),
  key word wrong 76 (44.6, 10.92). Non-key misheard words still matter in part (entity choice from read results, tool
  verbs: "vendor", "giữ chỗ" -> "ghi chú", "done" -> "thôi").
- Five OOF readings (exp7, m10, B, s2027, s2028) vs avg5, all 5,036 clips: words where all agree 84 %, correct
  98.2 % (key 98.8 %); disputed 16 %, correct 62.4 % (key 82.0 %); 2,883 of 3,608 wrong avg5 words (80 %) are in
  disputed spans.
- Restatement (denoise first turn): validation key words wrong heard 141 -> restated 132 (fixed 33, broken 24; 18
  samples only broken: mean 41.4, 2.73 pts). Probe runs (2,318 restated requests, 6 fold models): fixed 121 (75 in
  another reading, 29 history/profile, 11 read results, 6 guesses), broken 125 (94 right in all 5 readings); 55 of
  1,924 key-clean requests got a key error from restating.
- Validation key words wrong after restating (132): wrong in all 5 readings 57 (4.45 pts, first error), right in
  1-4 readings 49 (3.99), heard right and broken by restating 26 (2.47). Training latest requests: 440 key words
  wrong in avg5, 207 offered by another reading; of 112 key words no reading hears (1,159 samples), 77 common
  (>= 10 train occurrences), 22 rare.
- Readings view (avg5 text + alternatives where readings differ): 1,240 / 1,545 latest requests show one, 3,047
  spans, +6.6 words mean (p95 +23); earlier turns +2.8.
- **Plan (details in the file):** Stage 0 oracle (0012 with gold text: all turns / latest only; rule: continue only
  if all-turns gold >= 76.57); Stage 1 code (view builder, train/infer/solve, simulated views for synth, tests);
  Stage 3 key-word-weighted continued training of the five speech adapters on acc3 (rule: latest critical_ok
  >= +2 points, WER interval not above 0, earlier turns not worse by > 0.3); Stage 2 after the 14 Nov reset: the
  best recipe + view, validation run and all-data run in parallel (rule: mean >= best + 1.0, halves within -1.0,
  no more repairs, time within limit); Stage 4 package and full public timing. Size 5.14B (5.59B with the full
  Qwen checkpoint). Nothing launched; waiting for the user's go.

### Stage 0 of the ASR plan: hearing oracle on validation (10 Nov 2026, ~16:55 GMT+7, written before the run)

User (10 Nov): "start stage 0". 0012's m1+m2 soup (attached from `tranbadat/lifemate-notes-aux`) on the 386
validation samples, 0012's inference settings (`--budget-s 60 --denoise`, plain decoder), plan
`scripts/plans/oracle_hearing.json`: GPU0 (a) `--transcripts gold` (every turn the said text); GPU1 (b)
`--transcripts auto:oracle_latest.json` = avg5_train.json with each sample's latest clip replaced by its
`audio_text` (1,208 of 1,545 latest clips change as strings, 332 of 386 in validation; the 3,491 earlier-turn clips
keep the avg5 text; private dataset `tranbadat/lifemate-oracle-text`). Each GPU runs all 386 (`--shard 0 --shards 1`).
Diffed against 0012's eval step: only --transcripts, --out, the adapter path form and the shard split differ.
- **Rule (from the plan, fixed before the run):** continue to Stage 2 only if (a) >= 76.57 (0012 + 5.0). Reported
  with it: (b), paired differences vs `outputs/notes-aux/aux_eval` (bootstrap as `compare_dpo.py`), halves, batches
  A/B/C, samples that flip, and the restated-request key-word counts with clean input.
- 17:00-17:18: every dataset upload to main hung before sending data (code `kg.py code` stuck at 0 % twice plus one
  4-minute-capped retry; `lifemate-oracle-text` create stuck after ~7 KB), while API calls, kaggle.com and
  storage.googleapis.com answered normally; the stuck CLI processes were ended. Changed: (a) runs alone now with
  main's existing code (`tranbadat/lifemate-code` 10:03 build; `infer.py` unchanged since commit 5851dc4, 09:38) and
  no extra dataset, split over both GPUs (`scripts/plans/oracle_all.json`, shards 0/1 of 2); (b) runs later when
  uploads work. The rule above uses (a) only, so the decision is unchanged.
- **Result (a), `tranbadat/lifemate-stage0-oracle` (17:18-17:47, 2x T4 shards), `outputs/stage0-oracle/oracle_all`,
  report `scripts/hearing_analysis/stage0_report.py` -> `outputs/stage0-oracle/stage0_report.json`:**
  every-turn gold **79.46 vs 0012 71.57: +7.90 (95 % +4.71..+11.23)**, wins 50 (+10.34 pts) / losses 16 (-2.45 pts);
  random half 80.77 vs 76.97 (+3.80, -0.04..+7.81), held-out apps 78.02 vs 65.63 (**+12.39**, +7.42..+17.72);
  batch A +6.21, B +7.99, C +8.35. Repairs 3 (0012: 7), abnormal stops 0. **Rule: 79.46 >= 76.57 -> continue to
  Stage 2.**
  - By the latest request as heard (avg5 vs gold, normalised, fillers dropped): heard exactly n=124 -0.02 pts (sanity:
    no change); only non-key words misheard n=179 70.93 -> 76.71 (+2.68 pts of the mean); a key word misheard n=83
    49.36 -> 73.69 (+5.23 pts). So non-key words carry about a third of the pool (entity choice, verbs).
  - By earlier turns: no earlier turns n=114 +3.23 pts (latest-only effect there); an earlier turn misheard n=200
    +4.71 pts (latest + earlier, separated by (b)); earlier turns heard exactly n=72 -0.04.
  - Restated request with gold input: exact 350/386 (with avg5 input 146/386); key words changed 13 in 11 samples. With
    clean input the denoise step mostly copies, so the breaks with avg5 input come from distrust of noisy input.
  - The 16 losses are input-change flips, not hearing: 4 stopped earlier (train_0234 took the other branch of an
    if-request), 5 same tools with different arguments (train_0770 note content with extra said words that the label
    omits; train_1264 "ba giờ" -> 03:00 instead of 15:00), 2 asked instead of acting, 3 extra calls, 2 other tools.
  - Measured pool 7.9 is about half the earlier regression estimate (~17): the correlational estimates overstated it.
    The view's upper bound (2.5 breaks + 4.0 choosable = 6.5) stays inside it; realistic +1.5..+3.5 unchanged.
- 17:50: the upload hang was IPv6: the CLI's connection to Google storage (2404:6800:4004::/48) sat in SYN_SENT with 9
  SYN retransmits; www.kaggle.com and api.kaggle.com are IPv4 only, so API calls and kernel pushes kept working and
  `curl` (happy eyeballs) hid it. Fix: `scripts/ipv4/sitecustomize.py` (getaddrinfo -> AF_INET) on the CLI's
  PYTHONPATH, now set by `kg.py` for every CLI call. With it `lifemate-oracle-text` uploaded on the first try (17:52)
  and (b) was pushed as `tranbadat/lifemate-stage0-latest` (plan `scripts/plans/oracle_latest.json`, 2 shards).

### Stage 1 of the ASR plan: the readings view in code (10 Nov 2026, 18:00-18:30 GMT+7, no GPU)

Stage 0 passed its rule, so per the plan Stage 1 started.
- `src/lifemate/view.py`: `build(main, others)` = main reading (avg5) with `{main option|other options}` where the other
  readings disagree. Tokens via `asr_eval.normal_tokens` per surface word, discourse particles ignored (`IGNORED`, a
  subset of build_pairs.FILLERS: words like đi/với/là/cái/này/đó stay meaningful); each reading aligned to the main one
  (difflib); dropped/added words take the neighbouring token; spans expanded to whole surface words and merged when
  they overlap or touch; options = main first, then by count; caps 6 spans (most disputed kept), 4 options, 6 words;
  a reading with no tokens or similarity < 0.5 is left out. Agreement -> the main text unchanged (tested).
- `view.ReadingsBank`: views for texts without audio (synthetic conversations) replay, per said word, the outcome
  pattern of the six readings on a real occurrence of that word; unseen words take a random rare word's pattern with
  blurred spellings. Built in train.py from the training items only (holdout excluded).
- Wiring: `--transcripts view:MAIN,OTHER,...` in `infer.load_transcripts` (train and infer), `infer.load_readings`;
  train.py builds the bank for `--synth` in view mode (own random stream, seed + 17), else ConfusionNoise as before;
  `solve.py --view` builds the view from the `--asr` readings (first = main). 110 tests pass (8 new in test_view.py).
- `scripts/hearing_analysis/view_check.py` -> `view_check.json`:

  | views | clips with braces | spans/clip | extra words | words in braces | right in braces | right outside | brace: main right | brace: other right |
  |---|---|---|---|---|---|---|---|---|
  | real train, latest (1,545) | 80.5 % | 1.91 | 2.9 (p95 13) | 14.6 % | 66.6 % | 98.1 % | 55.6 % | 18.3 % |
  | real train, earlier (3,491) | 54.5 % | 0.86 | 1.2 (p95 7) | 13.3 % | 65.3 % | 98.2 % | 54.0 % | 21.3 % |
  | public, all clips (1,933; full models) | 65.1 % | 1.35 | 2.2 (p95 11) | - | - | - | - | - |
  | real validation, latest (386) | 85.5 % | 2.03 | 3.3 | 15.5 % | 64.7 % | 97.6 % | 53.4 % | 17.3 % |
  | bank-simulated validation, latest (bank from non-validation clips) | 93.0 % | 2.60 | 2.3 | 17.2 % | 67.2 % | 98.5 % | 54.2 % | 22.7 % |
  | independent confusion noise, latest | 96.9 % | 3.69 | 4.1 | 26.4 % | 81.5 % | 99.6 % | 70.0 % | 27.5 % |

  The bank reproduces the real views (earlier turns likewise); independent noise draws (the first simulation, copy
  rate 0.6-0.8, also tried) made braces too easy (right word offered in ~38 % of braces vs 18 % real).
- Stage 2 plans written (not launched; after the 14 Nov 07:00 reset): `view_val.json` (= notes_aux_folds.json with
  `--transcripts view:auto:avg5_train.json,auto:medium_train.json,auto:medium10_train.json,auto:b_train.json,auto:s2027_train.json,auto:s2028_train.json`
  in train and infer; outputs v1, v2, view_eval), `view_full.json` (= aux_full_a.json + the view; v2026, v2027),
  `public_view2.json` (public views from the all-data readings). Readings staged in `outputs/readings/` (12 files,
  unique names, 5 MB) for a `lifemate-readings` dataset; attach it without lifemate-asr-text so `auto:` names are unique.

### Stage 0 (b), the latest-only view, and the six-reading bench (10 Nov 2026, 18:25-18:45 GMT+7)

- **Result (b), `tranbadat/lifemate-stage0-latest`** (17:53-18:24, `outputs/stage0-latest/oracle_latest`): only the
  latest request's text is the said text, earlier turns stay avg5: **79.78 vs 0012 71.57: +8.21 (95 % +5.07..+11.49)**,
  wins 52 / losses 14; random +4.37 (+0.54..+8.41), held-out apps +12.43; batch A +7.91, B +7.19, C +9.03. Latest
  heard exactly -0.26 (1 loss), key word misheard +5.30, only other words +3.17. Restated request exact 351/386.
  (a) - (b) = -0.32 pts: a perfect hearing of earlier turns adds nothing; the whole hearing pool is the latest request.
- **Change to Stage 1 (from (b)):** braces on the latest request only; earlier turns keep the main (avg5) reading.
  `infer.load_transcripts(spec, latest)` (infer passes the items' latest clips; train passes the training items'),
  synthetic conversations get `bank.view` on the latest request and `bank.readings(...)[0]` elsewhere, `solve.py
  --view` braces only `audio[-1]`. Braces in 1,244 of 5,036 clips; prompt growth on 300 real conversations mean
  +16.4 tokens (all turns: +31.7), p95 +44, max +81. At answer time only the latest clip needs the five extra passes.
  New test (test_view.py, 9 tests); 111 tests pass.
- **Stage 4 code:** `asr.WhisperReadings` = one Whisper base with the five adapters loaded unmerged (PEFT named
  adapters r0-r4); main reading = all five active, each at 1/5 of its scale (= the mean of the deltas, what
  merge_mean merges), then each alone; log-mel computed once per batch for the six passes. `lifemate/view_bench.py`
  times every public request (all its clips, batch 8, as solve.py) with the six readings and with the merged average
  (asr.Whisper "a+b+..."), and saves all readings. A local CPU check was not possible (only PhoWhisper-medium's config
  is cached here). Code uploaded to acc3 (18:30, build "readings view (stage 1) + six-reading speech bench"); plan
  `scripts/plans/view_bench.json`, input `chmchm1201/lifemate-asr-avg5-full`. `view-bench` sat QUEUED (user: delete
  and retry), deleted; `chmchm1201/lifemate-view-bench2` RUNNING 18:36 (retry loop `retry_fast.sh`: 2-minute queue
  check). The bench gives six readings to every clip, an upper bound for the latest-only package.
  `scripts/hearing_analysis/bench_report.py` compares timing and readings (answer-time vs saved) when it is collected.

### Six-reading bench v2 result, redesign, machine restart (10 Nov 2026, 21:40-22:00 GMT+7)

- **`chmchm1201/lifemate-view-bench2` (acc3, 18:36-19:20): stopped at its 42-min deadline, no files saved** (results
  were written only at the end). Log lines (T4, all clips of a request, batch 8): readings model (one base, five
  unmerged PEFT adapters: an averaged pass with all five active at 1/5, then each alone) **16.95 / 25.01 / 45.78 /
  28.73 s** against the merged averaged model **0.94 / 1.29 / 2.46 / 1.52 s**: 18-19x, where six passes would be 6x.
  Cause: decoding is kernel-launch bound at these batch sizes, and every unmerged LoRA layer adds several small
  kernels per adapter per step (five active adapters in the averaged pass). Parameters: 0.937B (base + five
  adapters) vs 0.764B. Verdict: unmerged adapters are unusable under the 30 s limit.
- **Redesign (`asr.AdapterSwap`, `asr.WhisperReadings`):** the main reading from today's merged averaged model
  (`Whisper(name, "a+b+...")`, unchanged), the five single readings of the latest request from one more base copy
  whose LoRA target weights are reset from a saved copy and given one adapter: `W = W0 + (B @ A) * scaling`, PEFT's
  merge operation, so each single pass runs at merged speed. Test `tests/test_adapter_swap.py`: weights equal
  `merge_adapters(base, [adapter k])` bit for bit in float32 and with float16 weights, after switching back and forth
  (no drift). GPU memory: two models + W0 copy of the target weights + float32 factors, about 5.2 GB (today 1.5 GB).
  Distinct parameters unchanged (0.937B). 113 tests pass. `view_bench.py` v3: per request `main_s` (today's step)
  and `singles_s` (five single readings of the latest clip, switches included), results rewritten every 20 samples,
  GPU memory and switch time recorded; CPU smoke run on a tiny random Whisper with five random adapters passed.
  `bench_report.py` rewritten for it. Code uploaded to acc3 (21:53); `chmchm1201/lifemate-view-bench3` pushed
  (`--hours 1.0`, deadline 0.85 h).
- **Machine restart at 21:39:43** cleared /tmp (the scratchpad scripts) and killed both watchers (view-bench2 and the
  pairs-full chain). `pairs-full` itself kept RUNNING on Kaggle. The queue-retry helper now lives in the repo:
  `scripts/retry_push.sh ACCOUNT OWNER BASE "OPTIONS" PLAN DEADLINE` (retries as BASE-r2, BASE-r3, ...). The
  pairs-full watcher was rebuilt and restarted (21:52): on COMPLETE it pushes `public-pairs2` with the settings
  above (`--hours 2 --from-kernel dngnguyc/lifemate-pairs-full --dataset dngnguyc/lifemate-asr-text`, deadline 1.6 h),
  waits for it and collects it.

### Stage 3 screen: hard-example speech training on exp7 (10 Nov 2026, 22:00-22:15 GMT+7; rule fixed before the run)

- **Code (`asr_train.py`):** `--init-adapter` continues an adapter (`{fold}` = the held-out fold); `--key-weight W`
  counts the tokens of key words W times (weighted mean of the token losses, equal to the model's own loss with unit
  weights); `--key-repeat N --key-oof F` puts training clips whose reading in F got a key word wrong N times into each
  epoch. Key words = `keyword_gain`'s: words of the arguments of the conversation's calls (ids skipped), number and time
  words, digits. Tests `tests/test_asr_keys.py` (4).
- **Counts (local, exp7 out-of-fold `medium_train.json`):** key words 18,512 of 72,063 words, in 4,219 of 5,036
  clips; 1,076 clips misheard a key word (464 of 1,545 latest requests); per fold 700 / 726 / 726 training clips
  repeated (+21 % per epoch: 3,995 / 4,129 / 4,100 clips).
- **Run:** each exp7 fold adapter (`asr_medium/fold{k}/best`, trained without fold k) continues one epoch at lr 1e-4
  (exp7: 3e-4, 5 epochs) with `--key-weight 3 --key-repeat 2`; the held-out fold is then transcribed by its new
  adapter (same folds, seed 2026). Plan `scripts/plans/stage3_screen.json` (GPU0 folds 0 and 2, GPU1 fold 1), inputs
  `chmchm1201/lifemate-asr-avg` (fold adapters) and `chmchm1201/lifemate-asr-exp7` (`medium_train.json`).
- **Rule (screen):** `python -m lifemate.asr_compare outputs/exp7/asr_medium/medium_train.json <new> --rounds 2000`:
  1. latest requests (1,545): `critical_ok` up by at least 2.0 points;
  2. latest requests: the 95 % interval of the WER change not entirely above 0;
  3. earlier turns (3,491): WER change at most +0.3 points.
  Pass: the other four models (m10, B, s2027, s2028) get the same training (folds and all-data) and every reading is
  remade; that stage adds a fourth condition, the share of the main reading's misheard key words offered in a brace
  does not drop. Reported, not deciding: names / English words / numbers, `keyword_gain` on the 386 validation
  requests, and the brace share with exp7's new readings in place of the old.
- **Pushed:** code to acc3 at 22:12 (117 tests pass); `chmchm1201/lifemate-stage3-screen` RUNNING 22:14 (`--hours 1.3`,
  deadline 1.15 h). Report: `scripts/hearing_analysis/stage3_report.py outputs/stage3-screen/s3` (checked on the old
  readings standing in for new: 73.9 / 9.21 % reproduced; brace share today 214 of 629 = 34.0 %). The watcher
  collects JSON and log files only (no adapters).
- **Result (`chmchm1201/lifemate-stage3-screen`, 22:14-22:58, every step exit 0: 21.4 / 17.9 / 22.0 min; peak 3.8 GB):**
  400-clip WER per fold before/after the epoch 8.05 → 8.72, 10.14 → 10.31, 8.36 → 8.32. Training loss from the first
  logged steps 0.025-0.03: each fold model had already fit these clips over 5 epochs, so the clips misheard by
  held-out models are not hard for it. `stage3_report.py` (rows `outputs/stage3-screen/s3/compare_vs_exp7.json`):

  | Slice | WER exp7 → new (95 %) | key terms right (`critical_ok`) | names | English | numbers | exact +/- |
  |---|---|---|---|---|---|---|
  | latest requests (1,545) | 9.21 → 9.43, +0.22 (-0.01, +0.43) | 73.9 → 74.4 | 88.2 → 88.7 | 74.8 → 74.6 | 98.4 → 97.5 | +53 / -50 |
  | earlier turns (3,491) | 8.55 → 8.58, +0.03 (-0.22, +0.28) | 81.0 → 81.9 | 84.0 → 85.2 | 81.4 → 81.5 | 96.2 → 95.2 | +134 / -141 |
  | latest, validation 386 | 10.66 → 10.72, +0.06 (-0.40, +0.53) | 67.6 → 70.5 | 85.4 → 89.4 | 69.2 → 70.0 | 95.2 → 93.5 | +8 / -8 |
  | latest, held-out apps 184 | 10.60 → 10.49 | 66.7 → 71.7 | 87.4 → 90.5 | 71.6 → 74.3 | 80.0 → 80.0 | +3 / -4 |

  `keyword_gain` (386): predicted +0.11 (-0.34, +0.58); key 124 → 115, other 188 → 198. Brace share 214 → 221 of 629
  (34.0 → 35.1 %).
- **Decision by the rule: FAIL (condition 1: +0.5 against +2.0); Stage 3 dropped.** Stage 2 uses today's readings.
  Not pursued: key-word weights from the start of training (the weights would shape all 5 epochs), about 3 GPU-h for
  exp7's folds alone and about 20 GPU-h for five models with folds and all-data copies, for an expected +0.3 to +1.

### Six-reading bench v3 result and lookup decoding (10 Nov 2026, 22:50-23:10 GMT+7)

- **`chmchm1201/lifemate-view-bench3-r2` (acc3, 21:58-22:50; deadline reached after 602 of 634 requests, files
  saved every 20):** load 195 s; GPU memory 4.81 GB after load, peak 5.34 / 5.51 GB; a weight switch 0.08 s. T4
  seconds per request: today's step (averaged model, every clip) mean 1.81, p95 2.96, max 4.13; the five single
  readings of the latest clip (switches included) mean **7.41**, p95 12.92, max 18.75; in all mean 9.23, max 22.88.
  Each single pass costs about as much as the whole main pass: plain decoding takes one decoder pass per token, and
  the latest request is the longest clip of a sample. Main reading = saved avg5 reading on 1,483 of 1,573 clips
  (94.3 %; the saved ones were decoded in batches of 16 across the split, these per request); single readings =
  saved on 577-585 of 602 latest clips; view = view from saved readings on 522 of 602; braces 520 vs 521.
- **Change: single readings decoded with the main reading as draft (`asr.lookup_decode`).** One clip at a time; each
  decoder pass checks up to 24 guessed tokens (the main reading's tokens after the decoded tail's latest n-gram,
  `DraftAligner`), keeps them up to the first mismatch, adds that position's greedy token, and cuts the rejected
  guesses from the self-attention cache. Same tokens as plain greedy decoding up to float16 near-ties. Tests
  `tests/test_lookup_decode.py`: equal tokens for a right, a one-wrong, an empty, a shifted and a random draft; a right
  draft takes at most 2 passes. `Whisper.transcribe_ids` returns the main reading's tokens for the drafts. 119 tests
  pass. `view_bench.py` records passes per request; `bench_report.py OUT [EARLIER]` compares the single readings with
  v3's plain ones. Code uploaded to acc3 23:05; `chmchm1201/lifemate-view-bench4` pushed (`--hours 0.8`, deadline 0.6 h).
- **Result, `chmchm1201/lifemate-view-bench4` (acc3, 22:57-23:19, both shards exit 0, all 634 requests;
  `outputs/view-bench4/view_bench`):** load 99 s; GPU 4.81 GB after load, peak 5.34 / 5.51 GB; switch 0.08 s. T4
  seconds per request: main step mean 1.82, p95 3.04, max 4.28; five single readings of the latest clip mean **1.63**
  (v3 7.41), p95 3.00 (12.92), max 5.47 (18.75); in all mean 3.45, p95 5.49, max 8.24 (v3 9.23 / 22.88). Decoder passes
  per single reading: mean 6.8 for 49.1 tokens (plain decoding: 49.1). Single readings = v3's plain ones on 2,980 of
  3,010 (99.0 %; 574 of 602 latest clips with all five equal); the 30 others differ inside mumbled stretches (fp16
  near-ties: one clip and 24 tokens per pass here, batches of 16 and one token per pass there). Against the saved
  readings: main = saved avg5 on 1,826 of 1,933 clips; singles 609-615 of 634; view = view from saved readings on 552
  of 634 (87.1 %, v3 86.7 %); braces 550 vs 551.
- **Reading:** the view's speech cost is solved: +1.6 s mean, +5.5 s worst on a T4, about +0.7 / +2.2 s on the A30 at
  2.5x. The package check (all 634 public requests through Docker, LLM included) is still Stage 4's last step, after
  Stage 2 keeps. The 13 % of views that differ from the saved ones differ the way two decodings of the same clip do,
  so training on saved views and answering with fresh ones adds no systematic shift.

### Stage 2 launched on the new account acc6 (10 Nov 2026, 23:10-23:35 GMT+7)

- The user added acc6 (thangnd11, 30 h unused, reset 14 Nov 07:00 GMT+7), so Stage 2 no longer waits for the reset.
  Quotas read 23:15: main 9.18 h, acc2 6.21, acc3 5.61, acc4 7.80, acc5 9.38, acc6 30.00.
- acc6 setup (23:15-23:22, `kg.py --account acc6`): `upload lifemate-data data/slim/train+public_test` (slim, no
  audio, 39 MB), `code` (BUILD 23:21:01 "readings view, lookup-decoded singles"), `upload lifemate-readings
  outputs/readings` (12 files, 5 MB). First log: 2x Tesla T4, internet (model download), right code build.
- **(a) validation run `thangnd11/lifemate-view-val`**, RUNNING 23:24: `bash scripts/retry_push.sh acc6 thangnd11
  view-val "--hours 12 --dataset thangnd11/lifemate-readings" scripts/plans/view_val.json 11.6` (= `kg.py --account
  acc6 push --hours 12 --dataset thangnd11/lifemate-readings view-val jobs -- --plan "$(tr -d '\n' <
  scripts/plans/view_val.json)" --deadline-hours 11.6`). 0012's recipe (`notes_aux_folds.json`) with the
  latest-request view of avg5 + the five single readings in training and validation; log: "braces in 914 of 5036
  clips" (914 of the 1,159 training requests; earlier turns plain). Expected end about 11:00-11:30 on 11 Nov.
- **(b) all-data run `thangnd11/lifemate-view-full-r2`** (`view_full.json`, seeds 2026/2027, deadline 11.7, same
  push options): `view-full` sat QUEUED for 2 min, was deleted, and `-r2` was RUNNING at 23:31 (both runs at once on
  acc6). A watcher collects its JSON/log files when it ends and pushes `public-view2` from its output (`--hours 2`,
  deadline 1.6). Expected end about 11:00 on 11 Nov, the public file about 13:00.
- The base recipe has no pairs: their public result comes about 06:00 on 11 Nov, and the view stays the only change
  against 0012.
- **Rule for (a), fixed in ASR_IMPROVEMENT_PLAN.md before the run:** mean >= 72.57 (0012 71.57 + 1.0); neither half
  (random, held-out apps) below 0012's by more than 1.0; no more broken calls than 0012; time per request within the
  limit. Side measure: key words broken and fixed by restating. If (a) keeps, (b)'s public file is the second check.
- acc6 quota: about 23.4 h for (a) and (b), about 1.6 h for the public run.
- **23:38 the user removed (a):** "remove view val, I will test it direct on public test on web, keep only view full".
  `kg.py --account acc6 cli kernels delete -y thangnd11/lifemate-view-val` at 23:39 (its watcher stopped); acc6 had
  used 0.42 h. The view is judged on the public score of (b)'s file (`public-view2`, chained), as the pairs were; the
  validation rule above no longer applies.
- Check that the deleted run stopped: acc6 GPU used 0.42 h at 23:39:52 and 0.68 h at 23:55:07, +0.26 h in 0.25 h of
  wall time, the pace of one session. Only `view-full-r2` counts.

### Run monitoring (11 Nov 2026, from 00:10 GMT+7; the user asked to watch both runs against the 12 h limit)

- Built-in protection, both runs: `train --max-hours 11.2` stops training at the cap and saves (the cosine runs by
  clock time too, so the learning rate is ~0 at the cap); the adapter is also saved every 100 steps; `jobs
  --deadline-hours 11.7` stops any step still running, so the kernel ends before Kaggle's 12 h. Kaggle offers no
  download of a running kernel's files, so nothing can be saved from outside before a run ends.
- Progress at 00:04: `pairs-full` (training since ~15:54) steps 960 and 860 of 1,314 at 490 min: the first ends at
  ~671 min, the second is stopped by the cap at ~1,180 steps (~1.8 epochs) at ~03:06; lr 3.4e-5 on both (clock
  decay); pair contrasts 1,222 attached, 0 skipped; pair_right 0.81-0.88. `view-full-r2` (training since ~23:42)
  step 40 of 1,314 at 21 min; cap ~10:54, jobs deadline ~11:13, Kaggle limit ~11:31.
- Monitor (scratchpad `monitor_runs.sh`): every 30 min status + live log of both; alerts on ERROR, Traceback, CUDA
  error, a failed or skipped step, a deadline stop, a memory restart, or no new step for an hour.

### Pairs all-data run finished; public file ready (11 Nov 2026, 03:10-03:50 GMT+7)

- `dngnguyc/lifemate-pairs-full` COMPLETE 03:10 (`outputs/pairs-full`, logs and metrics only): s2026p 1,314 of 1,314
  steps, 2.0 epochs, 666 min; s2027p stopped by the 11.2 h cap at 1,183 steps, 1.8 epochs, 672.5 min (clock-decayed
  lr ~0 at the cap); both `train exit=0`; pair contrasts 1,222 attached, 0 skipped.
- `dngnguyc/lifemate-public-pairs2` (chained watcher) RUNNING 03:10:57, COMPLETE 03:44 (both shards `infer exit=0`,
  31.4 / 31.8 min); mean 5.41 s per sample, slowest 13.9 s; 6 repairs.
- **File for the user's upload: `outputs/public-pairs2/submission_public_pairs2.jsonl`**: 634 rows in public_test
  order (= final-soup3's), unique ids, 0 format errors, 41 empty call lists (aux-full4 38, final-soup3 38). Final state
  equal to aux-full4 on 489 of 634 rows (145 differ; aux-full4 vs final-soup3 differed on 114), to final-soup3 on 483.
- Reading the score (said before): two copies here, four in aux-full4 (68.71); my estimate ~69.0, luck about ±2.
- **public-pairs2 public score: 64.51** (user upload, 11 Nov 2026): **-4.20 vs aux-full4 (68.71)**, -4.49 vs
  final-soup3 (69.00); about four times the rough paired SE (~1 point), and far more than two copies vs four can
  explain. **Decision: pairs inside SFT DROPPED** (ledger 0018_pairs-full, discard).
- What changed (vs aux-full4's file): it ends by asking the user on **135 of 634** requests (aux-full4 92); calls per
  request 2.35 -> 2.21 (fewer calls on 74 requests, more on 36); of the 145 requests with another final state, 74 use
  other tools, 43 the same tools with other argument values, 18 stop earlier, 10 add calls. The same failure as the
  step-preference DPO run (asks 168 vs 44 on validation): the ask-vs-act pairs were balanced in count (132:131), but
  the model still moved toward asking. The view-full run has no pairs, so it is unaffected; no combined run.
- Monitor false alarm 08:24: the status call for the finished `pairs-full` failed (network/API), so the monitor read
  its log, and the Kaggle CLI's own Tracebacks matched the alert pattern. Fixed (09:35): only `view-full-r2` is
  watched, a failed Kaggle call skips the cycle (alert only after 2 h of unreadable status), the alert pattern holds
  training signals only (failed or skipped step, deadline stop, CUDA error, memory restart). Check at 09:33:
  `view-full-r2` RUNNING, steps 1,120 and 1,160 of 1,314 at 592 min, lr 7e-6, no failure line; the faster copy
  reaches ~1,314, the other ~1,270 by the cap (~10:54).
- **Why public-pairs2 dropped (analysis 11 Nov ~10:00; same avg5 transcripts in both files, so hearing is not the
  cause).** The restated request (first turn before `</think>`; the detail `request` field is the transcript itself):
  aux-full4 rewrites the transcript on 328 requests (539 edits, 42 with a number/time edit), pairs on 318 (498 edits,
  45); the two restatements are identical on 447 of 634. Of the 145 requests with another final state, 84 have the
  identical restatement, so most changes come after it. Main change: **51 requests now end in
  `sys.ask_missing_info`** where aux-full4 completed the task (8 the other way); in 45 of them the model had already
  made 1-4 calls and stopped right before the write action (transfer, booking, parking reserve), on requests that
  state everything needed (public_0083 gold price then transfer, public_0128 alarm + wallet transfer, public_0187
  flight + parking, public_0199 train + parking). 30 of the 51 have an identical restatement. At roughly half a
  request's score each, the 51 asks explain about 4 points, most of the -4.20. Likely source: the 117 genuine
  "acted instead of asking" pairs taught "ask before a money or booking action", and it spread to requests where gold
  acts. Check for public-view2 (no pairs): ask count against aux-full4's 92.

## Stage 2 all-data view run finished; public file ready (11 Nov 2026, 10:48-11:30 GMT+7)

- `thangnd11/lifemate-view-full-r2` COMPLETE (script end ~10:48, Kaggle COMPLETE ~10:50, 12 h limit was ~11:31):
  v2026 1,314/1,314 steps (2.0 epochs, 669 min), v2027 1,272/1,314 (1.94 epochs, 672 min, stopped by `--max-hours
  11.2` with lr already 0); both exit 0, peak 13.03 GB. aux-full4's copies were cut at 1,191-1,296 steps, so
  training length does not handicap the view model.
- `thangnd11/lifemate-public-view2` (watcher push 10:50, plan `public_view2.json`: `--adapter
  auto:v2026/adapter,auto:v2027/adapter` merged 0.5/0.5, view of the six public readings, `--lookup 10`, 2 shards):
  34.6 / 34.4 min, both exit 0. Merged in final-soup3's id order (scratchpad `check_public_view2.py`):
  `outputs/public-view2/submission_public_view2.jsonl`, 634 rows, unique ids, keys id/tool_calls/state_hash, no
  malformed call, 40 empty call lists (aux-full4 38).
- Against aux-full4's public file: the view (braces) was shown on 551/634 latest requests (83 had five agreeing
  readings); 0 restatements carry a brace; restatement identical on 276/634; final calls identical on 381/634.
  Stops: done 531, asked 101, repeat 2 (aux-full4: 537 / 92 / 4, max_steps 1). Ask flips: 25 new asks, 16 dropped,
  76 shared (pairs-full: 51 new, 8 dropped); 23 of the 25 new asks have a changed restatement, so they follow the
  hearing, not a general ask bias. Time 5.75 s mean, 14.6 s max per request (T4), 7 repairs.
- Judged on public by the user (no validation run). Reference aux-full4 68.71 (four copies); a two-copy file starts
  ~0.5 behind (final1 1 copy 66.68 vs final-soup3 3 copies 69.00). If the view wins: two more view copies on acc6
  for a four-copy model, then the package (`export_models --asr-view-adapters`; Docker build waits for the user's go).
- **Public score (user, 11 Nov ~11:45): 69.72 = new best** (+1.01 vs aux-full4 68.71, +0.72 vs final-soup3 69.00),
  with two copies instead of four. Alone, +1.0 is inside public noise (~±3 for a 634-row public set with 253 rows
  changed), but it agrees with Stage 0 (hearing holds +7.9 on validation) and asks only churned. **View KEPT**:
  ledger `0019_view-full2` (keep; now the accepted baseline, LB-only).
- Prepared, not pushed (waits for the user's go): `scripts/plans/view_full_b.json` (same recipe, seeds 2028/2029,
  `{out}/v2028`, `{out}/v2029`) for acc6 (17.88 h left, reset 14 Nov 07:00 GMT+7):
  `bash scripts/retry_push.sh acc6 thangnd11 view-full-b "--hours 12 --dataset thangnd11/lifemate-readings"
  scripts/plans/view_full_b.json 11.7` (same acc6 code dataset as copies 1-2, so the four copies share code), then
  `scripts/plans/public_view4.json` (four adapters, 0.25 each) with `--from-kernel thangnd11/lifemate-view-full-r2
  --from-kernel thangnd11/lifemate-<view-full-b slug> --dataset thangnd11/lifemate-readings`, `--hours 2`, deadline 1.6.
- User question (11 Nov ~12:00): is the restating step (`--denoise`) removed? No: kept since the user's 2 Nov decision,
  and the view plan relies on it (section 4: restatement still trained to gold, agreed words copied, choice only inside
  braces). Public check (word alignment of the restatement against the view, digits/punctuation not normalised):
  12,941 agreed words and 1,457 brace groups on 634 requests; agreed words changed by the restatement: view model 140
  (1.08 %) in 99 requests vs aux-full4 234 (1.81 %) in 149 requests (-40 %). Not all changes are errors (number
  format, context fixes).

## Ablation: what speech changes and the restating step did to the latest request (11 Nov 2026, CPU only)

User request: measure separately how much the speech changes and the Qwen3.5 restating step (`--denoise`) contributed
to the input text and to the 69.72 file. Script `scripts/hearing_analysis/ablation_69_72.py`, output
`scripts/hearing_analysis/ablation_69_72.json`. Only saved runs were used; no GPU. Words are compared after
`normal_tokens` (numbers spelled out) with fillers dropped. A key word is a gold argument word, a number word or a
time word. Intervals are paired bootstraps over requests.

**A. Speech only, latest request** (out-of-fold readings; "best pick" means the best option chosen in every brace of
the view, an upper bound of what the view offers):

| | exp7 single | avg5 (five-copy) | view, best pick |
|---|---|---|---|
| WER, 1,545 train | 9.66 | 7.73 (−1.93, −2.22..−1.65) | 4.86 (−2.87 vs avg5) |
| key words wrong, 1,545 train | 6.60 | 5.12 (−1.48) | 3.15 (−1.97 vs avg5) |
| WER, validation 386 | 11.40 | 8.99 (−2.41, −3.01..−1.81) | 5.95 (−3.04) |
| key words wrong, validation | 7.88 | 6.04 (−1.84, −2.75..−0.92) | 3.73 (−2.31) |
| exact requests, validation | 25.9 % | 32.1 % | 45.9 % |

**B. Restating, validation** (H = heard, R = restated, words of the said text):

| run | H WER | R WER | R − H | fixed | broken | key fixed / broken | score |
|---|---|---|---|---|---|---|---|
| soup + exp7 speech | 11.40 | 10.61 | −0.79 (−1.42..−0.15) | 177 | 102 | 41 / 31 | 65.34 |
| soup + avg5 speech | 8.99 | 8.79 | −0.20 (−0.80..+0.47) | 124 | 93 | 27 / 30 | 66.71 |
| 0012 + avg5 speech | 8.99 | 8.73 | −0.26 (−0.85..+0.36) | 132 | 85 | 33 / 24 | 71.57 |
| 0012 + said text | 0.00 | 0.82 | +0.82 (+0.54..+1.14) | 0 | 54 | 0 / 14 | 79.78 |

The restating step helps clearly only on the weaker exp7 input. On avg5 input it fixes about as much as it breaks.
On perfect input it still changes 54 words (14 key words, 12 requests broken, mean score 31.6). These word counts
undersell the step: switching it off cost −7.72 on public (next section), so its value is not in the words it edits.

**C. Restating on public, view model (69.72) vs aux-full4 (same recipe, plain avg5 text); no gold:** words that all six
readings agree on, changed by R: 91 of 11,931 vs 186 (−51 %; requests 63 vs 121). In 1,457 braces R kept the main
reading 927 vs 1,035 times, took another speech model's reading 273 vs 91 times, and wrote something else 257 vs 331
times. Whether the picks are right cannot be measured on public. On train out-of-fold views, inside braces the main
reading is right 55.6 % and another reading 18.3 %.

**D. Score effect of each change, measured on different base models (the effects do not add up exactly):**
- Five-copy speech, same LLM: validation +1.37 (−1.49..+4.16; soup 65.34 → 66.71); public +2.60 (final1 64.08 → 66.68).
- Restating on/off: validation +2.91 (−1.10..+6.93), on the early exp9/exp10 model with exp7 speech only.
  **Measured later the same day on public with the 69.72 model: switching it off gave 62.00 (−7.72)**; see the next
  section, "Public run with the restating step switched off".
- View: public only, +1.01 vs aux-full4 (two copies vs four; the copy handicap is ~0.5). No validation run exists
  (view-val deleted 10 Nov). Public noise for a paired gap is about ±2-3 (estimated from the validation pair spreads,
  not measured).
- Ceiling: perfect latest request on 0012 +8.21 (+5.16..+11.47); random half +4.37, unseen-apps half +12.43.

**Gaps, and what would close them:** (1) the view's effect on restating and score with gold text: a view fold model
on validation (~12 GPU-h); (2) restating off on the current recipe: the same session with a second inference arm where
the restatement is forced to the main reading (needs a small `solve` change). Not launched. Gap (2) was answered
instead by the user's public run without `--denoise` (next section: 62.00 vs 69.72); gap (1) stays open.

## Public run with the restating step switched off (11 Nov 2026, 11:59 GMT+7)

User request: switch off the model's rewrite and run the 69.72 inference again, judged on public.
- `thangnd11/lifemate-public-nodn` (acc6, pushed 11:59 GMT+7), plan `scripts/plans/public_view2_nodn.json` =
  `public_view2.json` without `--denoise` (out `{out}/public_nodn`). Same adapters (`view-full-r2` v2026 + v2027, 0.5
  each), same six public readings and view, `--lookup 10`, same acc6 code dataset. No code change: without
  `--denoise` the first turn opens with the empty think block (`prompts.GEN_PREFIX`), the form every later turn has
  in training, so the model goes straight to its first call. The first turn never had this form in training.
- Watcher (scratchpad `watch_slug.sh` + `check_public_nodn.py`) collects it and writes
  `outputs/public-nodn/submission_public_nodn.jsonl`; checks include view braces copied into call arguments.
- Judged on the public score against 69.72 (the user's choice; no validation arm). A paired public gap below about
  ±2-3 is a tie (estimate).
- **Finished 12:28 GMT+7** (28.9 / 28.0 min, both exit 0). `outputs/public-nodn/submission_public_nodn.jsonl`: 634
  rows in final-soup3's id order, unique ids, keys id/tool_calls/state_hash, 0 malformed calls. No first turn holds a
  think block (the rewrite is really off). View text copied into a call value (a brace or bar in an argument
  string): 0 rows (69.72: 0). The watcher's own brace counts are wrong (they matched JSON braces) and were redone by
  hand.
- Against the 69.72 file: final calls identical on 393/634 (69.72 vs aux-full4: 381/634); asks 93 vs 101; empty call
  lists 27 vs 40; stops done 531, asked 93, repeated call 9 (vs 2), step cap 1; repairs 17 vs 7; time 4.79 s mean
  (vs 5.75), 14.7 s max per request (T4).
- **Public score (user, 11 Nov): 62.00 vs 69.72 = −7.72**, far outside public noise (about ±2-3). The rewrite (restating
  step, `--denoise`) is worth about +7.7 public on the view model; it stays in training, the public runs and the
  Docker package. Ledger `0020_public-nodn` (discard). This is much more than the word counts showed (fixes ≈
  breaks on validation): the rewrite matters mostly as the step where the model settles the request (braces,
  numbers, names) before acting. The +2.9 of 1 Nov (early model) underestimated it.
- Caveat: this was an inference-only switch on a model trained with the rewrite, so the −7.72 is the rewrite's value
  plus the cost of a first-turn format the model never saw in training. A model trained without `--denoise` was
  tested only on 1 Nov (−2.91). Either way the answer is the same: keep the rewrite. Do not test dropping it again.

## Independent review and plan to the private test (11 Nov 2026, finished 13:08 GMT+7, analysis only, no GPU)

User (11 Nov): independent audit, feasibility of 80 public, one methodology; nothing launched. Written to
`METHODOLOGY_REVIEW.md` (repo root). Script `scripts/review/audit_11nov.py` (CPU, saved runs; public through inputs and
our outputs only). New plan file `scripts/plans/view_val_diag.json`. Quotas read: main 9.18 h, acc2 6.21, acc3 5.60,
acc4 7.80, acc5 5.01, acc6 17.39 (reset 14 Nov 07:00 GMT+7).
- **Audit (0012, 386):** hearing 8.21 / agent 20.22 points; random half 4.4 / 18.7, unseen-apps half 12.4 / 21.9; with
  perfect text the halves are 81.3 and 78.1. First errors, heard → perfect text: different tool 5.37 → 2.63, read
  id/name 3.24 → 1.53, write number/date 2.85 → 2.85, optional argument (read) 2.73 → 2.59, (write) 2.20 → 2.16, free
  text 2.53 → 2.21, ask/act 1.88 → 2.05, no call 1.30 → 0.52. Wrong state 74 samples 19.2 pts → 45 / 11.7; right
  state with other calls 70 / 9.3 → 67 / 8.6. Needless asks cost 3.72 → 1.64 pts, needless empty answers 5 → 2.
- **Time spans:** 9 validation requests, 22.2 heard / 37.0 perfect text; 6 in fold training, 0 in `synth_samples.jsonl`
  and `synth_held.jsonl`; gold `minutes` arguments: 28 validation samples (17 right heard, 20 perfect text), 0 in fold
  training (they sit in held-out apps). Habit rules (`scripts/eda/post_rules.py`) on 0012: +0.30, 3 samples.
- **Flips:** best per sample over 16 heard-text validation runs 84.98; 67 samples (12.81 pts) perfect in no run.
- **Public vs validation:** 0012 at the public batch mix 73.4 (perfect text 81.6) against 67.61 on public. Braces per
  100 words of the latest request, public (all-data readings) vs train (out-of-fold): A 6.07 vs 4.37, B 10.14 vs 8.90,
  C 11.00 vs 10.58, so the speech models disagree more on public (the 10 Nov line "fewer braces on public" holds over
  all clips only). Public batch B ends in an ask 14.0 % (train gold B 4.6 %). 284 public answers call a public-only app.
- **Feasibility (estimates):** perfect hearing on public ~77-82; 80 public < 3 %; target 71-73.
- **Plan (rules fixed in the file before any run):** Step 1 view validation twin on acc6 (`view_val.json`, ~10 GPU-h;
  rule of ASR_IMPROVEMENT_PLAN.md: mean >= 72.57, halves within -1.0, repairs <= 7) + Step 1b perfect-text and
  plain-text arms; Step 2 time/number drills as a second side task (KEEP: number/date first errors 16 -> <= 10 or
  `minutes` right >= 22 of 28, mean >= twin - 0.5, halves within -1.0, repairs <= +2, asks <= +10); Step 3 beam
  hypotheses as more view options, only if hearing loss left after the view >= 4.0 and offered share of misheard key
  words >= 50 % (today 34.0 %); Step 4 four all-data copies of the highest recipe that passed. One wave after the
  reset (14 Nov 07:15), twins and all-data copies in parallel; public upload = veto only (< 67.2). Waiting for go.
- **Later the same day (user: ignore the time limit, how high can it go):** `improve_plan.md` (repo root), plan only.
  Order: step 0 four-fold cross-validation over the 1,545 samples (fold 0 = today's split; paired noise ~±1.7, estimate)
  with the view twin as baseline; step 1 hearing (speech model fine-tuned on open dialect speech first, a second
  speech-model family as a sixth reading, beam hypotheses as options; checks: key terms +2, offered share of misheard
  key words 34 % -> >= 45 % / >= 55 %); step 2 Gemini-generated conversations on the real training environments, only
  if Gemini scores >= 82 on the 386 with said text (0012: 79.78), with resume across sessions and a same-steps control;
  step 3 call-level voting between three models (check: voting vs averaging on 0012's copies); step 4 drills; step 5
  similar solved examples in the prompt; step 6 final copies. Estimates: validation 79-83, public 75-78, 80 public
  ~15-20 %, ~450-500 GPU-h. `METHODOLOGY_REVIEW.md` now points to it and marks the rows ruled out by the deadline only.

## Phase 0 of improve_plan.md: four-fold cross-validation and the view baseline (11 Nov 2026, from 15:00 GMT+7)

User's goal: finish phase 0, running independent parts in parallel; if GPU quota runs out, use TPU (re-push up to 5
times while queued, then wait ~24 h).

**Review of the step as written (about 50 GPU-h → about 38).** The plan counted fold 0 twice (the view twin *is*
fold 0); the perfect-text / plain-transcript diagnostic now runs in the twin's session instead of its own; every
evaluation uses `--lookup 10` (decided 8 Nov, missing from `view_val.json`). Not taken: reusing the six random-fold
copies of the 0012 recipe (`outputs/dpo-fold{1,2,3}`, ~2 GPU-h to score as pairs), because their folds hold out no app
and the unseen-apps floor would rest on fold 0's 184 samples (±5); one copy per fold (halves every four-fold test;
two single copies of one recipe differ by ±3.66 on 386, e1 vs e1s2, so four folds of singles ≈ ±1.8, but pair-vs-pair
noise was never measured and the shipped model is a pair). Dropped from the plan: template conversations for the
held-out apps (the recipe never had them for fold 0; E2 was dropped 4 Nov), which would have made folds 1-3 a
different recipe.

**Folds** (`scripts/make_cv_folds.py` → `src/lifemate/folds_cv.json`; `data.id_set("cv:K")` = training holdout,
`"cvscore:K"` = scored ids, `"cvheld:K"` / `"cvrandom:K"` its two parts; tests `tests/test_cv_folds.py`, 123 pass).
- Fold 0 = `splits.json` unchanged (184 held-app + 202 random). Folds 1-3 split the other 1,159 the same way: a group
  of long-tail apps (≤ 45 non-validation gold samples, ≤ 1 in batch A, not called by `synth_samples.jsonl`) is held out
  by gold calls, plus a random share stratified by batch and call count (seed 2026).
- A fold-K model also skips every other sample whose gold calls use a group-K app (fold-0 random samples, samples using
  two groups' apps); those are not scored in fold K.
- First build held `shopping_list` (fold 1) and `notes` (fold 3), which 15 and 12 template conversations call; rebuilt
  with template-called apps excluded (test added).

| Fold | Scored (held / random) | Trains on | Notes kept | Held apps |
|---|---|---|---|---|
| 0 | 386 (184 / 202) | 1,159 | 1,055 (91 %) | door_lock, fitness, learning, library, package_tracking, subscriptions |
| 1 | 387 (175 / 212) | 1,105 | 712 (64 %) | appliances, email, home_automation, home_energy, household_chores, loyalty, music, robot_vacuum |
| 2 | 386 (148 / 238) | 1,122 | 687 (61 %) | bike_rental, fuel_price, maps, medication, news, podcast_radio, video_meeting |
| 3 | 386 (126 / 260) | 1,088 | 681 (63 %) | calculator, exchange_rate, flights, home_security, lottery, tasks, tv |

Unseen-apps samples over the four folds: 633 (fold 0 alone: 184). Notes cover only the 1,159 non-validation samples, so
folds 1-3 keep ~62 % side-task coverage against 91 % on fold 0 (paired tests inside a fold are unaffected; Gemini notes
for the 386 would restore it, about 2.2 USD, waiting for the user).

**Comparison:** `scripts/compare_cv.py "A_fold0,A_fold1,..." "B_fold0,..." --rule` (paired bootstrap resampled within
each fold; all / held / random / per fold / per batch; step-0 rule: gain ≥ +1.0, lower end > −0.5, unseen apps ≥ −1.0).
Reproduces `compare_runs.py` on fold 0 (0012 vs 0008: +6.23, [+2.10, +10.15]).

**Fold 0 run** `thangnd11/lifemate-view-cv0` (acc6), RUNNING 15:04 GMT+7, plan `scripts/plans/view_val_cv0.json`
(= `view_val.json` + `--lookup 10` + the diagnostic chained: GPU0 perfect latest text, GPU1 plain avg5 transcript, all
386 each), `--hours 12 --dataset thangnd11/lifemate-readings --dataset thangnd11/lifemate-oracle-text`, deadline 11.6 h.
New dataset `thangnd11/lifemate-oracle-text` (oracle_latest.json, 0.6 MB). Log at 15:15: 6 readings, braces in 914 of
5,036 clips; 1,716 conversations (1,152 real), 1,055 notes, 1,052 side examples; 1,121 steps, ~0.49 min/step, peak
13.0 GB → training ends ~00:30, results ~01:30-02:00 Thu 12 Nov.
- Decision rule (unchanged from METHODOLOGY_REVIEW.md step 1, fixed before the result): mean ≥ 72.57, neither half more
  than 1.0 below 0012, repairs ≤ 7 → view confirmed and folds 1-3 train the view recipe; 70.57-72.57 → view only if
  broken key words < 24; below 70.57 → folds 1-3 train the aux-full recipe (0012's).

**Folds 1-3 (after the 14 Nov 07:00 reset, in parallel on acc2 / acc4 / acc5):** plans `scripts/plans/cv{1,2,3}_view.json`
and `cv{1,2,3}_aux.json` (the fold-0 recipe with `--holdout-file cv:K --drop-held-notes`, scoring `--ids-file
cvscore:K --lookup 10`), ~8.1-8.3 h training each. `lifemate-readings` uploaded to acc2, acc4, acc5; the new code
(data.py + folds_cv.json) still has to be uploaded to them before the push.
- **Notes for the 386 (decision, 11 Nov ~15:40):** the Gemini key has no money left. The user asked whether a Haiku
  subagent could write them; no: Claude does not write training reasoning (8 Nov safeguard stop, project rule), whichever
  Claude model. Folds 1-3 run with the existing 1,055 notes (~62 % side-task coverage, fold 0 91 %); comparisons stay
  paired inside each fold.
- **Smoke run** `dangvudinh/lifemate-cv1-smoke` (acc2, 15:24-15:31, ~0.15 GPU-h of hours that expire at the reset; plan
  `scripts/plans/cv1_smoke.json`: 3 training steps + 6 fold-1 samples, view recipe on GPU0, aux recipe on GPU1): all
  steps exit 0. `cv:1` holdout works on Kaggle: 1,105 training samples, 1,666 conversations (1,102 real), notes of 343
  held-out samples dropped → 712 notes, 711 side examples; scoring took fold-1 ids only (`cvscore:1`). Scores 0 after 3
  steps, as expected. The fold 1-3 plans are cleared to run.
- **Fold 1 started early, view recipe** `tranbadat/lifemate-cv1-view` (main), RUNNING 15:44 GMT+7, plan
  `scripts/plans/cv1_view_main.json` (= `cv1_view.json` with `train --max-hours 8.5` so scoring fits main's 9.18 h),
  `--hours 9.15 --dataset tranbadat/lifemate-readings`, deadline 9.0 h. Uses main's hours that expire at the 14 Nov
  reset: if fold 0 confirms the view, Saturday needs folds 2-3 only; if not, this run is set aside and fold 1 trains the
  aux recipe on Saturday. Expected ~1,013 steps (~8.3 h at 0.49 min/step, inside the cap; at 0.525 min/step the cap
  ends it near 970 steps with the cosine finished). `lifemate-readings` and the new code uploaded to main first.
- TPU not used for phase 0: bf16 vs the T4's fp16, a port of train.py (static shapes, attention backend, loss scaling,
  copies per chip) and a 10-24 h queue would put a hardware difference into every paired comparison on those folds.

## Weight-space programming (arXiv 2611.09382) applied to the agent (11 Nov 2026, from 16:00 GMT+7)

User's goal: apply the method of Hu et al., "Exploring weight-space programming: capabilities, generalization, and
limitations" (arXiv 2611.09382, v1 6 Nov 2026) to the current best model; build the validation from
`METHODOLOGY_REVIEW.md`; aim at 80 public without fitting public.

**What the paper does.** No training: an agent edits a trained model's weights directly (rescaling attention heads or
MLP parts, sparse column changes, rank-one updates), guided by two tools on development data: generation score and
teacher-forced log-probabilities. An edit is found on one development batch, confirmed on fresh development data, and
kept only if it holds; otherwise the original weights stay (6 of their 16 searches kept the original). Gains were large
on a weak 0.8B model (MATH-500 +29 pp) and small or negative on 9B (math candidate +29.7 dev, −0.35 held-out). Not tested
on agentic tasks; selection on development data is its own stated risk.

**How it maps here (`src/lifemate/wsp.py`, `infer --edit`, `tests/test_wsp.py`).**
- Target: the averaged LoRA change of the agent (base + Σ w_k Δ_k). An edit program rescales that change per group of
  modules: global, kind (attention / MLP), depth third (early 0-10 / mid 11-21 / late 22-31), kind×depth, or one
  layer. Merged into the base before decoding: no extra parameters, no extra time; the package only needs
  `export_models` to apply the same program.
- Edits are programs, not neuron lists, so a program found on one model can be applied to another copy of the same
  recipe (fold models → all-data model). Neuron-level edits would not transfer between separately trained copies.
- Teacher-forced tool: `python -m lifemate.wsp tf` reads every gold conversation once per program on the unmerged model
  and records per sample the gold NLL, the share of gold tokens the model picks itself, and whether it picks all of them.
- Not taken: rank-one "ask less" steering (the 4 Nov ask-bias logit rule, its closest relative, hurt the random half);
  attention-head rescaling (no signal pointing at heads; many degrees of freedom on 194 samples).

**Data roles (fixed 11 Nov 16:20, before any score).**
- Discovery D1 / confirmation D2: the 386 fold-0 samples split 194 / 192 by part and batch
  (`scripts/wsp/make_wsp_split.py` → `scripts/wsp/wsp_split.json`).
- Search model: 0012's fold pair (aux recipe, plain avg5 transcript), adapters uploaded as `bach7904/lifemate-aux-fold0`.
- Test (never used for choosing): the edit program applied to the view-recipe fold models, which are different models:
  fold 0 `thangnd11/lifemate-view-cv0` (386) and fold 1 `tranbadat/lifemate-cv1-view` (387 fresh samples).
- Public: one upload of the all-data 69.72 model with the kept program, as a veto only (below 67.2 → revert).

**Wave 1 (acc4, two sessions):**
- `wsp-alpha0`: generation on all 386 with the global factor α ∈ {1.0, 1.3, 0.85, 1.15, 0.7, 1.5}
  (`scripts/plans/wsp_alpha_fold0.json`; `--adapter-weights α/2,α/2`, same `--lookup 10`, α = 1.0 rerun in the same
  session as the paired baseline).
- `wsp-tf0`: teacher-forced probe of 22 programs on the 386 (`scripts/plans/wsp_tf_fold0.json`, programs in
  `scripts/wsp/programs_tf1.json`): the six α values (calibration against wave-1 generation), attention / MLP at 1.25
  and 0.8, each depth third at 1.25 and 0.8, each kind×depth at 1.3.

**Decision rules (fixed before results).**
1. Calibration: the probe may choose group programs only if, over the six α values, its mean gold NLL on D1 ranks the
   generation scores on D1 with Spearman ≥ 0.6 and puts the generation-best α within one grid step of the NLL-best.
   Otherwise group programs are chosen by generation only (at most three, from the probe's per-group direction).
2. Candidate: a program is a candidate if its D1 generation gain over α = 1.0 is ≥ +1.0.
3. Confirmation (the paper's step): D2 gain ≥ 0 and 386-sample paired gain ≥ +1.0 with neither held / random half
   below −1.0, repairs not up by more than 3, asks not up by more than 8. Else the original weights stay (DROP).
4. Test: the confirmed program on both view fold models, pooled paired gain over 773 samples ≥ +0.7, lower end of the
   95 % range > −1.0, unseen-apps part ≥ −1.0. Only then the all-data public run.
5. No second tries: a program that fails 3 or 4 is closed, and its neighbours on the grid are not tried in its place.
- Fold 1 log at 16:00: 1,105 samples, 1,666 conversations, 712 notes / 711 side examples, 1,011 planned steps,
  ~0.52 min/step (fold 0: 0.49), peak 12.7 GB. The 8.5 h cap will end training near 980 steps (97 %, cosine finished by
  time); scoring then has only minutes to spare before the 9.0 h deadline. If it is cut, the adapters are saved and the
  missing fold-1 samples get scored in a short session after the reset. Watchers: `scripts/watch_kernel.sh` (polls every
  5 min and survives network errors; `kg.py wait` died on a local DNS failure at 15:51).

**Related research read (11 Nov, while the adapters uploaded) and what it changes.**
- Takehi et al., "Sparks of weight-space programming" (MIT CSAIL post, 2 Nov 2026), the source of 2611.09382: the one LM
  edit that worked removed a fault (Qwen3.5-0.8B looping to the token cap; one MLP-written direction subtracted from
  64 columns in layers 15 and 19); on Gemma 3 270M, whose errors were ordinary reasoning errors, edits did nothing
  ("could remove an obstacle that hid an ability, but could not add an ability the model lacked"). Nothing larger than
  0.8B, nothing agentic. For us: weight edits can at best remove behaviour faults (needless asks under mishearing:
  3.72 pts heard vs 1.64 perfect text; repeated calls), not the reasoning and hearing errors that hold most points.
- Gradient-free coefficient search: LoraHub (Huang et al., COLM 2024; black-box search of per-module coefficients on
  few-shot NLL + L1) and evolutionary merging (Akiba et al. 2024, CMA-ES over per-layer coefficients). Same shape as
  the `wsp tf` probe; both warn that many coefficients make the search unstable → keep the program families small.
- ExPO (Zheng et al., ICML 2024): extrapolating the fine-tuned delta (α > 1) helped DPO/RLHF models; α is tuned on a
  dev set like a decoding setting. Supports the α > 1 arms.
- WiSE-FT (Wortsman et al., CVPR 2022): interpolating toward the base (α < 1) helps under distribution shift (shown for
  CLIP, not LLMs). Supports the α < 1 arms on the unseen-apps half.
- Model Stock (Jang et al., ECCV 2024): t = N cos / (1 + (N−1) cos) from the angle between copies. **Measured on 0012's
  pair (`scripts/wsp/model_stock.py`): cos 0.042 overall (attn 0.035, MLP 0.046; early 0.009, mid 0.041, late 0.070;
  per module median 0.022), so t = 0.08.** LoRA copies are nearly orthogonal, so Model Stock's thin-shell assumption
  fails here; t = 0.08 would nearly remove the fine-tune. Not run. It does show each copy carries a large copy-specific
  part that averaging cancels (the soup halves it per doubling), which fits the measured soup gains.
- ASA (Wang et al., arXiv 2602.04935) and heading-anchored steering (arXiv 2607.05790): tool intent is linearly
  decodable from mid-layer activations; unconditional steering trades false calls for missed calls, a probe-gated
  signed steer avoids that. Matches our 4 Nov ask-bias failure (unconditional). A gated ask/act steer is the one
  fault-removal edit worth a later wave, only if wave 1 leaves budget; not run now.

**When to edit Qwen's own weights, not only the LoRA change (fixed 11 Nov, before any measurement).** Wave 1 rescales
only the averaged LoRA change. A direct rank-one edit of base matrices (the paper's actual move) is tried only if all
four checks pass, each with its evidence logged here:
1. Fault, not missing ability: in samples that ask (or stop, or repeat a call) where gold acts, the gold action is a
   near miss under teacher forcing (its first-call tokens rank 2nd or have log-prob within 2 nats of the chosen
   token) in at least half of them. Hint so far: needless asks 3.72 pts heard vs 1.64 perfect text (0012).
2. Readable: a linear probe on mid-layer activations at the first-call decision separates "asks, gold acts" from
   correct asks with held-out AUC ≥ 0.75.
3. Not already fixed by wave 1: no wave-1 arm cuts needless asks by a third without losing ≥ 1.0 elsewhere (missed
   asks, wrong calls) on the 386.
4. Shared: the direction measured on the fold-0 and fold-1 view models has cosine ≥ 0.5.
Size: the fault covers ≥ 20 samples over the scored folds. Checks 1 (first half) and 3 come free from wave 1; checks
1, 2 and 4 need one probe run (~1 GPU-h, decision margins + activations). Any failure → base weights stay untouched.

**Change of search model (11 Nov ~16:35, before any score).** The upload of 0012's adapters to acc4 ran at 10-20 KB/s
over the phone hotspot (23.8 MB sent after ~45 min, 500 ms RTT, retransmits; it would have taken hours) and was
stopped. acc4 already holds `bach7904/lifemate-fold1-adapters` = `dpo-fold1` f1a/f1b: two copies of the same aux recipe
as 0012, trained without folds_dpo fold 1 (387 random samples outside the 386) but **with** the 386. So:
- discovery D1 / confirmation D2 = fold 1 split 195 / 192 by batch (`wsp_split.json["fold1"]`; the fold-0 halves are
  kept in `["fold0"]` but no longer used for discovery). Fold 1 has no held-out apps, so the unseen-apps floor is only
  checked at the test stage;
- test stage is cleaner than planned: the 386 (view-cv0 model) never touched discovery; for CV fold 1 (cv1-view model)
  only the 244 of its 387 samples outside folds_dpo fold 1 are scored (143 overlap removed) → 630 test samples;
- plans `scripts/plans/wsp_alpha_dpo1.json`, `wsp_tf_dpo1.json` (same arms and programs as above, `--ids-file fold:1`,
  `auto:f1a/adapter,auto:f1b/adapter`, avg5 out-of-fold transcripts); analysis `scripts/wsp/analyze.py --split fold1`.
- Rules 1-5 unchanged, except "neither held / random half below −1.0" in rule 3 reads "random below −1.0" (no held half).
- Pushes: first pair ERROR in 1 min (kg.py options placed after the name; ~2 min of quota); `wsp-tf1` v2 ERROR in 1 min
  (inline program list taken for a path, Errno 36; fixed with `wsp.load_programs` + test, code re-uploaded to acc4).
  `bach7904/lifemate-wsp-alpha1` RUNNING since ~16:40, `wsp-tf1` v3 pushed ~16:50 (machine clock). Progress
  17:36: probe 6/22 programs (~7.3 min per program per GPU, the six α done); alpha arm 2 of 6 (~28 min per arm, end ~19:45).

**Wave results, fold 1 (11 Nov 19:36 GMT+7).** Sources: `outputs/wsp-alpha1/decision.json` (analyze.py, `--split fold1`),
`outputs/wsp-tf1/tf/tf.{0,1}.jsonl` (22 programs; the deadline cut `mlp:mid 1.3` at 274/387 and `mlp:late 1.3` at
193/387 samples, so they are compared on their common samples only).

Generation, global factor α on the dpo-fold1 pair (387 samples, gain vs α=1.0, paired bootstrap 95 %):

| α | D1 | D2 | all | gain D1 [95 %] | gain all [95 %] | asks |
|---|---|---|---|---|---|---|
| 0.7 | 72.03 | 65.94 | 69.01 | −1.29 [−4.6, +2.0] | −0.48 [−2.7, +1.7] | 44 |
| 0.85 | 72.06 | 66.06 | 69.08 | −1.25 [−3.7, +1.0] | −0.41 [−2.0, +1.2] | 46 |
| **1.0** | 73.31 | 65.61 | 69.49 | — | — | 47 |
| 1.15 | 72.50 | 66.98 | 69.76 | −0.81 [−2.8, +1.1] | +0.27 [−1.6, +2.2] | 54 |
| 1.3 | 72.97 | 64.67 | 68.85 | −0.35 [−3.0, +2.3] | −0.64 [−3.0, +1.8] | 57 |
| 1.5 | 71.00 | 62.90 | 66.98 | −2.31 [−6.3, +1.5] | −2.51 [−5.5, +0.6] | 65 |

Rule 2 (D1 ≥ +1.0): **no α is a candidate**. 0.7-1.3 is flat within noise; 1.5 loses and asks more (65 vs 47 asks).

Rule 1 (calibration): Spearman(generation D1, −NLL) over the six α = 0.600, best α by both = 1.0 → PASS, on the
boundary (n = 6). Probe, paired NLL change vs unedited on the same samples (% of total gold NLL; negative = better):
best `late 0.8` −0.50 % [−0.95, −0.04] on D1 / −0.15 % [−0.52, +0.25] on D2; `attn 0.8` −0.16 % / +0.15 %; all
other 19 programs are worse on D1 (e.g. α 1.15 +2.28 %, `mlp 1.25` +2.91 %, `late 1.25` +1.82 %). For scale, α 0.85
(+0.31 % NLL) and α 1.15 (+2.28 %) moved generation by −1.25 / −0.81 on D1, so an NLL gain of 0.5 % is far below what
generation can detect. Reading: the averaged LoRA change already sits at the NLL optimum for every coarse group,
which matches the Sparks post (edits uncover hidden abilities; they do not add missing ones).

Per rule 1, the probe sends at most three group programs to generation: `late 0.8` and `attn 0.8` (the only two
better than unedited on D1). Run `bach7904/lifemate-wsp-group1` (acc4, pushed 19:38, plan
`scripts/plans/wsp_group_dpo1.json`, ~1 h), judged by rules 2-3 against the existing α=1.0 arm. Expected: no
candidate. If neither passes, WSP on the LoRA change is DROPPED and the base-weight edit is not attempted (its check
3, "wave 1 didn't fix it cleanly", presumes a fault that wave 1 never located).

### Weight-space edits of the speech model (11 Nov 2026, ~20:05 GMT+7, before any result)

User: "can you apply this method for ASR model as well do it in parallel?" Same method as the LLM wave: the averaged
LoRA change of the five-copy speech model (PhoWhisper-medium, r32 alpha64 on q/k/v/out_proj and fc1/fc2 in encoder
and decoder) is rescaled per group before it is merged; no new parameters, same speed.

- **Code.** `wsp` selectors gain the part `enc` / `dec` (also `part:kind`, `part:band`, bands per part's own 24 layers)
  and the kind `xattn` (decoder cross-attention); fc1/fc2 count as `mlp`. `asr.Whisper(..., edit=)`,
  `WhisperReadings(..., edit=)` (main reading only) and `asr_ctx_eval --edit`. Tests: `test_whisper_parts_and_kinds`,
  `test_whisper_edit_scales_exactly_the_selected_part` (alpha/r = 2 as in the real adapters: the empty program equals
  `merge_adapters`; `{"enc": 0.5, "dec:xattn": 2}` scales exactly 18 / 12 modules and leaves 18 alone). 130 tests pass.
- **Measurement.** Real decoding, not a probe: each arm decodes all 5,036 train clips out of fold (fold k by the mean
  of its five fold-k adapters, as `asr_avg5.json` made `avg5_train.json`), plain greedy. Scored by `asr_compare`
  (normalised WER, critical_ok; bootstrap over whole samples). Speech has many more scored units than the agent
  (~580 latest requests per half), so a WER change of 0.1-0.2 is measurable, unlike the agent score.
- **Halves** (`scripts/wsp/make_asr_split.py` → `asr_split.json`, seed 20261112): train samples outside the 386,
  halved by sample within each speech fold: D1 discover 579, D2 confirm 580 samples. The 386 are the test.
- **Arms** (`scripts/plans/wsp_asr1.json`, 16, all fixed now): `e_base` {} (drift check: must equal
  `avg5_train.json`); all ×0.7 / 0.85 / 1.15 / 1.3 / 1.5; enc ×0.8 / 1.25; dec ×0.8 / 1.25; xattn ×0.8 / 1.25; mlp
  ×0.8 / 1.25; enc:early ×1.25; enc:late ×1.25.
- **Rules** (`scripts/wsp/analyze_asr.py`): A candidate = D1 latest-request WER change ≤ −0.10 with 95 % upper end < 0.
  B confirmed = A, D2 latest change ≤ 0, D1+D2 latest upper end < 0, D1+D2 all-turn change ≤ 0, critical_ok not lower,
  latest change negative in ≥ 2 of 3 folds. If two confirmed arms come from different groups, one product arm runs once
  under the same rules. C choose the confirmed arm with the best D1+D2 latest change. D test on the 386 (untouched until
  now): latest change ≤ 0 and critical_ok not lower. E end-to-end: the view-cv0 agent on the 386 with the edited main
  reading (no drop > 1 point: a no-harm check, since the agent run cannot see a 0.2 WER change), then the all-data
  public run, veto below 67.2 (the LLM wave's veto). No second tries; failure at any step = speech stays as is.
- **Expected:** small. Averaging five near-orthogonal copies shrinks each copy's own part to a fifth; an α above 1
  could undo some of that (ExPO), or the average may already be best, as the LLM wave found.
- Run `chmchm1201/lifemate-wsp-asr1` (acc3, 5.6 GPU h left), inputs as `asr-avg5` (`lifemate-asr-avg`, kernels
  `b-synth-s1`, `-s2`, `asr-s2027`, `-s2028`), code build "wsp: speech edits".

**Probe-picked group edits, result (11 Nov 20:19 GMT+7).** `bach7904/lifemate-wsp-group1` complete (387/387 per arm;
arms copied into `outputs/wsp-alpha1/` and scored by `analyze.py --split fold1`, `decision_group.json`):

| arm | D1 | D2 | all | gain D1 [95 %] | gain D2 | gain all [95 %] | asks |
|---|---|---|---|---|---|---|---|
| unedited (α 1.0) | 73.31 | 65.61 | 69.49 | — | — | — | 47 |
| `late 0.8` | 73.48 | 66.39 | 69.97 | +0.17 [+0.0, +0.5] | +0.78 | +0.47 [−0.1, +1.2] | 46 |
| `attn 0.8` | 72.80 | 67.19 | 70.01 | −0.51 [−2.6, +1.0] | +1.57 | +0.52 [−0.7, +1.9] | 49 |

Rule 2 (D1 ≥ +1.0): neither is a candidate. **Decision: weight-space edits of the agent's LoRA change DROPPED** (all
24 generation arms and 22 probe programs: the unedited average is at the optimum within noise). The base-weight edit
is not attempted (no localised fault found). No second tries, per rule 5. The speech-model wave continues separately.

**Base-weight (Qwen) edit, free checks 1 and 3 (11 Nov ~20:45 GMT+7).** Unedited arm `a1.0` of `wsp-alpha1` (387
samples) with the probe's `{"all": 1.0}` rows (gold tokens the model would not pick itself, teacher-forced, avg5 text):
- Check 1 (fault is a near-miss in ≥ half of the failures): 146 failing samples (30.51 points lost per sample on
  average); 40 have ≤ 2 gold tokens the model would not pick (8.64 points), 52 have 3-5, 51 have 6-15, 3 more. 40/146 =
  27 % < 50 % → **fails**. (Passing samples also miss tokens: only 72 of 241 match gold exactly, mostly restatement
  wording, so token counts overstate near-misses if anything.)
- Check 3 (a wave-1 edit fixes the near-misses without breaking others): a1.5 fixes 12 near-miss failures but breaks
  23 passing samples; a1.3 8 fixed / 12 broken; late 0.8 0 / 1; 13 of 40 near-misses are fixed by some arm. A global push
  trades errors, as in the steering papers; a gated push would rest on ~23 fixed against ~23 broken samples of one fold,
  too few to learn or check a gate (check 4 needs a second fold).
- **Decision: no base-weight edit.** Proof: the two counts above, from `outputs/wsp-alpha1/*/detail.*.jsonl` and
  `outputs/wsp-tf1/tf/`.

**Speech edits, result (11 Nov 21:42 GMT+7).** `chmchm1201/lifemate-wsp-asr1` complete, all 16 arms × 3 folds (5,036
clips each), collected to `outputs/wsp-asr1/`; `analyze_asr.py --base e_base --avg5 ...` → `decision.json`.
- Drift check: the unedited arm equals `avg5_train.json` on 5,036 / 5,036 clips (the edit path reproduces today's model).
- Latest-request WER change against unedited (positive = more errors; base 7.12 on D1+D2, 8.53 on the 386):

| arm | D1 [95 %] | D2 | D1+D2 [95 %] | all turns | critical_ok D1+D2 | 386 |
|---|---|---|---|---|---|---|
| all 0.7 | +1.19 [+0.73, +1.69] | +0.96 | +1.07 [+0.77, +1.39] | +1.07 | 80.0 → 75.8 | +0.60 |
| all 0.85 | +0.21 [−0.03, +0.44] | +0.34 | +0.27 [+0.12, +0.42] | +0.29 | 80.0 → 78.8 | +0.22 |
| all 1.15 | +0.02 [−0.21, +0.22] | +0.22 | +0.11 [−0.03, +0.27] | +0.01 | 80.0 → 81.2 | −0.13 |
| all 1.3 | +0.40 [+0.11, +0.67] | +0.49 | +0.44 [+0.22, +0.66] | +0.29 | 80.0 → 81.2 | +0.42 |
| all 1.5 | +1.00 [+0.63, +1.34] | +0.93 | +0.96 [+0.70, +1.23] | +0.82 | 80.0 → 81.0 | +1.11 |
| enc 0.8 / 1.25 | +0.18 / −0.02 | +0.23 / +0.05 | +0.20 / +0.01 | +0.25 / +0.03 | 78.9 / 81.2 | +0.35 / −0.09 |
| dec 0.8 / 1.25 | +0.03 / +0.15 | +0.02 / +0.15 | +0.01 / +0.14 | +0.07 / +0.08 | 80.3 / 80.6 | +0.37 / +0.23 |
| xattn 0.8 / 1.25 | +0.01 / +0.04 | +0.13 / +0.10 | +0.06 / +0.06 | +0.04 / −0.02 | 79.7 / 80.7 | +0.07 / +0.09 |
| mlp 0.8 / 1.25 | +0.10 / +0.05 | +0.13 / +0.19 | +0.11 / +0.11 | +0.12 / +0.04 | 79.1 / 80.9 | +0.31 / −0.03 |
| enc:early 1.25 | −0.03 [−0.17, +0.11] | +0.10 | +0.03 | +0.02 | 80.0 | −0.09 |
| enc:late 1.25 | −0.09 [−0.26, +0.08] | +0.03 | −0.04 | −0.03 | 80.5 | −0.06 |

- Rule A (D1 ≤ −0.10 with upper end < 0): **no candidate**. The best, enc:late 1.25 (−0.09), has an interval across 0
  and is +0.03 on D2. The global α curve is a bowl with its bottom at 1.0 on both halves.
- Seen but not acted on (not a pre-set criterion; no second tries): stronger changes (α 1.15-1.5, enc 1.25) raise
  critical_ok on D1+D2 by about 1 point while total WER rises; on the untouched 386 critical_ok at α 1.15 falls
  (71.4 → 71.0), so it does not hold up.
- **Decision: weight-space edits of the speech model DROPPED**; the five-copy average stays as is. Like the agent, the
  averaged change already sits at the optimum within noise. GPU: ~1.4 h of acc3.

### Decision-level edit: push toward asking (11 Nov ~22:00 GMT+7, before any result)

Why (the paper's working edit removed one behaviour fault; free counts on `wsp-alpha1/a1.0`, 387 fold-1 samples):
- The agent **acts where gold asks** in 15 samples (3.88 points lost per sample) and asks where gold acts in 6 (1.42);
  3 Nov's model erred the other way (24 against 7), which is why the old penalty (`--ask-bias 2.0`, ask less) lost
  on the random half. Speech has no comparable fault: 6 of 5,036 transcripts repeat a word 3+ times, all real digit
  runs ("không không không").
- Stronger global settings fix part of it but change everything else: α 1.15 makes 5 of the 15 ask (+1.24 points)
  and adds 3 needless asks (−0.52), yet totals only +0.27; α 1.5: 8 fixed (+2.02), 12 needless (−1.46).
- So the edit touches one decision only: a negative `--ask-bias` raises the logit of `sys` where a tool name starts
  (`Generator.watch`/`pick`; positive values behave exactly as before; test
  `test_negative_ask_bias_turns_a_close_act_into_an_ask_and_nothing_else`; 131 tests pass). It equals a fixed shift
  of one output-layer logit at one decision point: no training, no new parameters, no time.

Run `bach7904/lifemate-wsp-ask1` (acc4, 2.55 GPU h left), plan `scripts/plans/wsp_ask_dpo1.json`: the dpo-fold1
pair, unedited weights, arms `--ask-bias −1.0` and `−2.0`, otherwise the settings of the `a1.0` arm it is compared to.
Rules (as LLM rules 2-5, with one change written now, for an edit whose purpose is to ask more): the cap "asks up by
≤ 8" becomes "needless asks (asked where gold acts) up by ≤ 4 on D1+D2". Candidate D1 ≥ +1.0; confirmed: D2 ≥ 0,
all ≥ +1.0, random ≥ −1.0, repairs ≤ +3. Then the test on the view fold models (386 + 244 samples, pooled ≥ +0.7,
lower end > −1.0), then one public run as a veto (< 67.2 → revert). Expected at best ≈ +0.7 to +1.0 (the ask part of α
1.15's effect); 80 is not reachable this way.

**Ask push, result (11 Nov ~23:15 GMT+7).** `bach7904/lifemate-wsp-ask1` complete (387/387 per arm), scored by
`analyze.py --split fold1` (`outputs/wsp-alpha1/decision_ask.json`; arms copied from `outputs/wsp-ask1/`):

| arm | D1 | D2 | all | gain D1 [95 %] | gain D2 | gain all [95 %] | asks | missed asks fixed | needless asks added | rest |
|---|---|---|---|---|---|---|---|---|---|---|
| unedited | 73.31 | 65.61 | 69.49 | — | — | — | 47 | — | — | — |
| ask bias −1.0 | 72.29 | 67.50 | 69.91 | −1.03 [−2.6, +0.0] | +1.88 | +0.42 [−0.7, +1.7] | 60 | 5/15 (+0.98) | 8 (−0.56) | +0.00 |
| ask bias −2.0 | 71.43 | 66.05 | 68.76 | −1.88 [−3.9, −0.3] | +0.44 | −0.73 [−2.4, +1.0] | 73 | 6/15 (+1.24) | 20 (−1.81) | −0.16 |

- Rule 2 (D1 ≥ +1.0): neither is a candidate; both also exceed "needless asks ≤ +4" (8 and 20). **DROPPED.**
- What it shows: the push acts only on the ask decision (−1.0 leaves every other sample's total unchanged, +0.00),
  but the model cannot tell a missing detail from a present one well enough: each fixed missed ask costs about 1.6
  needless ones at −1.0 and 3.3 at −2.0. The ceiling of this fault on fold 1 is the 3.88 points of missed asks, and a
  one-number push recovers +0.42 of it, inside noise. No second try (rule 5).

**Weight-space programming: closing summary.** Agent: 6 global factors, 2 group edits, 2 ask pushes in generation and
22 probe programs; speech: 16 edits on 5,036 clips. Nothing passed its pre-set rules; best agent arm +0.52 (noise),
best speech arm −0.04 WER (noise). Base (Qwen) weights: checks 1 and 3 fail. Public best stays 69.72 (0019); nothing
was uploaded and no model changed. GPU: acc4 ~8 h, acc3 ~1.4 h.

**Phase 0, fold 1 result (12 Nov 00:30 GMT+7, `tranbadat/lifemate-cv1-view`, view recipe).** Both copies trained all
1,011 steps (494 and 502 min, peak 13.0 GB); scoring took 17-18 min and covered all 387 `cvscore:1` samples, so no
make-up session is needed. Fold 1 mean **71.63** (unseen apps 58.26, n=175; random 82.67, n=212). This number only
counts toward the baseline if fold 0 confirms the view recipe (rule above); otherwise fold 1 is re-run with aux.

**Phase 0, fold 0 result and decision (12 Nov 01:21 GMT+7, `thangnd11/lifemate-view-cv0`).** Both copies trained all
1,121 steps (564 / 551 min); every infer exit 0, all 386 scored in each arm.

| arm (same view-recipe soup) | mean | unseen apps | random | vs 0012 (aux, 71.57) |
|---|---|---|---|---|
| readings view (the recipe) | **69.43** | 66.45 | 72.15 | −2.13 [−5.48, +1.11]; random −4.82 [−9.01, −0.86]; unseen +0.82 |
| plain avg5 transcript | 69.85 | 65.88 | — | +0.42 [−2.08, +2.92] vs the view arm |
| perfect latest-request text | 79.06 | 74.66 | — | +9.62 [+6.53, +12.95] vs the view arm |

- Rule (fixed before the run): 69.43 < 70.57 → **view recipe NOT confirmed; folds 1-3 train the aux recipe (0012's)**.
  The 69.72 public of 0019 was not confirmed on validation; the view adds nothing over the plain transcript on the
  same model (+0.42, noise). Hearing still costs ~9.6 points on this model (perfect text).
- Fold 1's view run (71.63) is set aside (not part of the baseline); its adapters stay usable as WSP test models.
- Fold 0 of the four-fold aux baseline = 0012's `outputs/notes-aux/aux_eval` (same recipe; fold-0 notes coverage 91 %).
- Folds 1-3 aux: quota now too low for a ~10.5 h session on every account (most left: acc6 7.1 h), so all three are
  pushed in parallel at the Sat 14 Nov 07:05 GMT+7 reset by a background job: `cv1-aux` acc2, `cv2-aux` acc4,
  `cv3-aux` acc5 (`scripts/plans/cv{1,2,3}_aux.json`, `--hours 12 --dataset OWNER/lifemate-readings`, deadline 11.6;
  code datasets checked 12 Nov 01:40: contain folds_cv.json, differ from local only by default-off WSP/ask-bias
  options). TPU not needed: GPU quota after the reset covers it. Results ~Sat 17:30-18:00.

## Cheap checks of improve_plan.md steps 1c and 3 (12 Nov 2026, from 09:30 GMT+7, rules fixed before any run)

The user's go (12 Nov ~09:30): run both checks in parallel on hours that expire at the 14 Nov reset; commit the code.
The 09:05 machine restart killed the background job that pushes folds 1-3 at the reset (rebuilt below).

### Step 1c: the averaged speech model's runner-up hypotheses as further brace options

- **Check A (from the plan, free):** hearing loss left after the view >= 4.0 points. Fold 0 (12 Nov 01:21): perfect
  latest text 79.06 against the view 69.43 on the same model, +9.62 → passes; Check B decides.
- **Code:** `asr.beam_decode` (beam search over one clip, length-normalised log-probability as transformers'
  `length_penalty=1.0`, stops when `beams` hypotheses finished or at the token limit; `beams=1` = `greedy_decode`;
  tests `tests/test_beam_decode.py`, 11) and `lifemate.asr_nbest` (each fold's averaged model, the five adapters trained
  without that fold as for `avg5_train.json`, decodes every latest request of the fold alone: 5 beams, 5 kept, distinct
  texts; each clip timed on the GPU with the encoder included, as at answer time).
- **Run:** plan `scripts/plans/nbest_check.json` (GPU0 folds 0 and 2, GPU1 fold 1), acc3, inputs as `asr-avg5`
  (`chmchm1201/lifemate-asr-avg`, kernels `b-synth-s1`, `-s2`, `asr-s2027`, `-s2028`).
- **Report:** `scripts/hearing_analysis/nbest_check.py outputs/nbest-check/nbest`. Views keep main = avg5; the new
  view adds the beam hypotheses to the five single readings as further "others" (same caps: 6 spans, 4 options).
  Dry run with no new hypotheses reproduces today: 214 of 629 = 34.0 %, 2.9 extra words.
- **Rule (fixed now), all on the 1,545 latest requests, out-of-fold:** PASS if
  1. the right word is offered for at least **50 %** of the main reading's misheard key words (today 34.0 %),
  2. braces add at most **2 x** today's words (today 2.9 per request → at most 5.8),
  3. the beam decode takes at most **1.5 s** per request on a T4 (mean).
  If PASS: the agent is retrained on the new views (one fold-0 session, after the reset) and judged by the Step 0 rule;
  the check alone changes no model. If FAIL: step 1c closed, no second try.

### Step 3: voting between models at answer time

- **Code:** `lifemate.vote`. Three members on one GPU: 0012's soup (the mean delta of m1 and m2 merged, the exact model
  `infer --adapter m1,m2` runs) and m1 and m2 alone, made as soup ± (delta_m1 − delta_m2)/2 by forward hooks on the
  LoRA target layers (hooks off = the soup untouched). At every step each member generates its turn; the tidied call
  two of three propose goes on, with no majority the soup's. Only the chosen call reaches the ToolEnv. Each member's
  cache is put back after its turn (`snapshot_cache`/`restore_cache`) and the chosen turn is fed to all with the next
  tail. `infer --vote` (row `vote_trace`: every member's call and the choice per turn). Tests `tests/test_vote.py` (4):
  hooks give each adapter's logits exactly, the majority rule, and every member's proposal over three turns equals a
  fresh run of that member on the whole conversation (lookup 0 and 4). Full suite 146 passed.
- **Run:** plan `scripts/plans/vote_check.json`, acc3, inputs `chmchm1201/lifemate-aux-adapters` (0012's m1/m2, the
  `notes-aux` fold pair) and `chmchm1201/lifemate-avg5-transcripts` (`avg5_train.json`, sha256 e747cb6b…, the file 0012
  used). Settings as 0012's `aux_eval` (no `--lookup`, `--denoise`, 386 samples) except `--budget-s 180` instead of 60,
  so the tripled time never cuts a sample (0012: mean 8.4 s, max 20.2 s).
- **Report:** `scripts/review/vote_check.py outputs/vote-check/vote_eval` against `outputs/notes-aux/aux_eval`.
- **Code check (must hold for the result to count):** every sample whose three members agreed at every turn has 0012's
  exact calls (the soup path is the same, no lookup).
- **Rule (fixed now):** PASS if the mean gain is at least **+1.0** and neither half (random / held-out apps) is more than
  1.0 below. PASS → the four-fold test once fold models exist, plus the time guard of improve_plan.md section 5.
  FAIL → step 3 closed, no second try. Reported, not deciding: seconds per request, asks, turns outvoted.

**Step 1c result (12 Nov ~10:45 GMT+7, `chmchm1201/lifemate-nbest-check`, acc3).** Both GPUs exit 0 (26.0 and
13.7 min), hypotheses for all 1,545 latest requests (4.94 distinct per request; the best beam equals the greedy main
reading on 82.5 %). `nbest_check.py` (rows `outputs/nbest-check/nbest/nbest_check.json`):

| latest requests | right word offered (of misheard key words) | words added by braces |
|---|---|---|
| today (five single readings) | 214 / 629 = 34.0 % | 2.9 |
| + beam hypotheses | **231 / 629 = 36.7 %** | 3.49 |
| beam hypotheses alone | 150 / 629 = 23.8 % | 1.07 |
| validation 386: today → with beams | 64 → 65 of 183 (35.0 → 35.5 %) | 3.28 → 3.86 |

Time of the beam decode on a T4: mean 1.33 s, p95 2.31 s, max 5.44 s.
- Rule: (1) 36.7 % < 50 % **FAIL**; (2) 3.49 ≤ 5.8 yes; (3) 1.33 ≤ 1.5 s yes. **Step 1c DROPPED** (no second try).
- Why: the beams of the averaged model mostly vary the words the five copies already dispute; where all five copies
  share a mistake, the averaged model's runner-ups share it too (17 more words offered out of 415 not offered today).
  Not deciding, a loose ceiling: the right word appears anywhere in some single reading's text for 53.9 % of the
  misheard key words, anywhere in some beam's text for 46.4 %, in either for 63.6 % (word anywhere in the text, not
  at its place, so far above what a brace can show). A different model family (step 1b) stays the route for the
  shared mistakes.

### Phase 0 folds 1-3 moved to the new accounts acc7/acc8/acc9 (12 Nov 2026, 10:40-11:06 GMT+7)

- The user added acc7 (datne11), acc8 (vhiminh), acc9 (chngque), each 30.00 GPU h unused (reset 14 Nov 07:00 GMT+7).
  Other accounts at 11:05: main 0.47, acc2 6.11, acc3 2.90 (vote-check running), acc4 1.93, acc5 5.01, acc6 7.14.
- Setup 10:41-10:57, one account at a time: `upload lifemate-data data/slim/train+public_test` (slim, no audio),
  `code` (BUILD stamps 10:42:52 / 10:50:15 / 10:55:12 "phase 0 folds aux recipe"), `upload lifemate-readings
  outputs/readings`. Check: code listing equals `src/lifemate` file for file (46 files, same sizes, plus BUILD.txt);
  readings 12 files with local sizes; data listing capped at 201 rows by the API, identical to acc6's slim dataset.
- Pushed 10:59, all RUNNING: `datne11/lifemate-cv1-aux`, `vhiminh/lifemate-cv2-aux`, `chngque/lifemate-cv3-aux`
  (`retry_push.sh <acc> <owner> cv<K>-aux "--hours 12 --dataset <owner>/lifemate-readings" scripts/plans/cv<K>_aux.json
  11.6`). First logs of cv1/cv2: 2x Tesla T4, the new build stamp, both trainings started with `--holdout-file cv:K`.
- **acc9 has no internet:** cv3's pip step cannot resolve pypi.org (Kaggle turns internet off on accounts without a
  verified phone), so it cannot download the base models and will fail. Fallback: `scripts/push_at_reset.sh` now
  pushes only fold 3 (acc5, Sat 14 Nov 07:05); folds 1 and 2 were removed from it. Restarted 11:06.
- Expected: cv1/cv2 end about 23:00-00:00 GMT+7 tonight.
- 11:19: the user verified acc9's phone. The internet-less `chngque/lifemate-cv3-aux` (RUNNING, 0.00 GPU h used) was
  deleted and fold 3 pushed again as `chngque/lifemate-cv3-aux-b` (same command), RUNNING 11:19:38. First log: no pypi
  errors, 2x Tesla T4, build 10:55:12, both trainings started with `--holdout-file cv:3`. The Saturday fallback
  (`push_at_reset.sh`) was stopped: all three folds run now, expected end about 23:00-00:30 GMT+7 tonight.

**Step 3 result (12 Nov ~12:00 GMT+7, `chmchm1201/lifemate-vote-check`, acc3).** Both GPUs exit 0 (104.0 and 105.6
min), all 386 samples. `vote_check.py` (`outputs/vote-check/vote_eval/vote_check.json`) against 0012's `aux_eval`:

| part | vote | soup (0012) | gain [95 %] | vote wins / soup wins |
|---|---|---|---|---|
| all 386 | 71.57 | 71.57 | **+0.00** [−1.04, +1.08] | 3 / 4 |
| random 202 | 77.22 | 76.97 | +0.25 [−0.74, +1.49] | 1 / 1 |
| held-out apps 184 | 65.36 | 65.63 | −0.27 [−2.17, +1.63] | 2 / 3 |

- Code check passes: 205 samples agreed at every turn, all with 0012's exact calls.
- Votes over 1,236 turns: all three agree 1,000; soup in a 2-1 majority 169; no majority 52 (soup's turn); soup
  outvoted 15 (15 samples, net 0.00 points). Asks 45 against 44.
- Time: mean 31.0 s per request (0012: 8.4 s), p95 51.9 s, max 75.0 s; 202 of 386 over 30 s.
- Rule: +0.00 < +1.0 → **FAIL. Step 3 DROPPED** (no second try).
- Why: two seeds of one recipe and their soup are too alike: where they part, the two copies rarely agree against the
  soup (15 turns), and with no majority the soup decides anyway. The 7.4 flip-prone points measured over 16 runs came
  from different recipes; voting could only use them with members trained differently, which needs those models
  first (steps 1 and 2), at 3-4x the time.

**Phase 0 folds 1-3, progress (12 Nov 12:06 GMT+7, live logs).** All three train both copies on 2x T4, peak 12.9-13.0 GB:
cv1 step 120/1,011 (61.5 min), cv2 step 120/1,012 (60.8 min), cv3-b step 80/994 (42.6 min); 0.51-0.55 min/step, so the
`--max-hours 10` cap is not reached and every step trains. Expected: training ends ~20:00-20:30, scoring of each fold
(387/386/386 samples, `--lookup 10`) done ~20:30-21:30 GMT+7. Background watchers wait and collect JSON/logs to
`outputs/cv1-aux`, `outputs/cv2-aux`, `outputs/cv3-aux-b`; then the four-fold aux baseline (fold 0 = 0012
`outputs/notes-aux/aux_eval`) by `scripts/compare_cv.py`. The Saturday push job stays stopped (user, 12 Nov).

## Step 4 of improve_plan.md: time/number drills as a second side task, fold-0 screen (12 Nov 2026, 13:20 GMT+7)

- **Design:** generated drills (`src/lifemate/drills.py`): a context time, a spoken fragment (sometimes with data as a
  tool returned it) and the value gold writes for one or two arguments, computed by code only (no model-written text).
  Families: clock times on a day (today, mai, mốt, weekdays, thứ X tuần sau, dates "hôm mười bảy" / "ngày hai mốt
  tháng mười"), daily device rules (HH:MM), "X phút nữa", spans (between two clock times, until now, stated durations;
  `minutes`, `delay_minutes`, `hours`, calendar `start`/`end`), offsets from read events (move, before, gap, length,
  delay), dates, money (words, digits, bare hundreds = thousands, foreign currency keeps its unit), percent, degrees,
  seats, quantities, savings terms, arithmetic on a read threshold. Frames are everyday ones; none names one of the six
  apps held out of fold 0, and `steps` / `valid_until` (held-out apps only) are not drilled. Caveat: `minutes` is a
  parameter of two held-out apps (fitness, learning); it is drilled in neutral frames, so the held-out half may
  overstate what unseen apps gain; the four-fold test is the judge of a KEEP.
- **Training format** (`prompts.encode_drill_pack`): a pack of 5 drills sharing one context time = one side example;
  system turn = the main SYSTEM text + the same "Bối cảnh" lines (time, weekday, next two weeks), no tools; each drill
  a user turn ("Dữ liệu: {json}" if any, the fragment, `[Bài tập: chỉ ghi giá trị của <params>]`) and an assistant turn
  (empty think block + compact JSON); loss on the answers only. Test prompts never carry the tag. `train --drills
  drills_fold0.jsonl`: 600 packs (3,000 drills), mean 808 tokens (Qwen tokenizer), ~16 % of the main tokens of one
  epoch, each pack used once per run.
- **Data gate (strictest step; on a failure the data is improved, never dropped)** `scripts/drills/drill_gate.py`,
  measured on the fold-0 pool (1,159 training rows outside the 386) with `outputs/readings/avg5_train.json`:
  D1 every phrase reads back (verify) and the readers agree with train gold on real pool phrases (clock >= 95 % gold
  text / >= 90 % readings, money the same, >= 20 cases); D2 >= 95 % of the in-scope gold argument signatures (kind,
  day offset, part of day / magnitude) seen >= 2 times have >= 3 drills; D3 every clock / day / money form seen >= 2
  times in pool readings has a drill share >= 0.5 x its pool share; D4 >= 97 % of drill words are pool words, no app
  or tool name; D5 politeness markers within 5 points of the pool, digits before each unit within 10 points; D6 context
  hours total variation <= 0.1; D7 no 8-word sequence shared with a holdout text (holdout used only to reject); D8 each
  convention agrees with >= 90 % of the pool's gold cases (fewer than 4 cases: none against it).
- **Gate iterations:** first build FAIL on D1 (extractor), D2 (80.5 %: far dates, nightly HH:MM rules, quantities,
  foreign amounts, savings terms missing), D3 (day+month), D5 (nha/giùm/với/giúp shares, digit shares from an old
  estimate), D7 (7 drills), D8 (detector noise: "hai mốt" read as mốt, "đô" amounts). Fixes: new forms and families,
  measured digit shares (giờ .20, phút .53 in the pool; table now .20/.68 to reach it with clock minutes), regional
  helper words, 22 h said "tối", holdout 8-gram rejection, stable event ids. Final build **PASS** on all eight
  (`src/lifemate/drills_fold0_gate.json`): D1 clock 64/65 gold, 63/64 readings, money 28/29, 26/27 (the misses are a
  self-correction "năm giờ, à không, năm rưỡi" and a conditional "hai triệu rưỡi, hổng thì hai triệu"); D2 41/41;
  D4 99.86 %; D6 0.078; D7 0; D8 thứ X 7/7, thứ X tuần sau 2/2, mai 81/84, mốt 1/1, bare hundreds 4/4.
- **Run:** `scripts/plans/drills_fold0.json` = 0012's recipe (`notes_aux_folds.json`) + `--drills drills_fold0.jsonl`,
  `--max-hours` 10.0 -> 10.7 (0012's slower copy trained 591 min; the drills add ~6 % tokens), scoring identical to 0012
  (386 ids, no lookup, budget 60 s, --denoise). acc7 (datne11) second slot, `--hours 12 --deadline-hours 11.6`.
- **Rule (fixed before the run; `scripts/review/drills_check.py`):** KEEP if (number/date first errors 16 -> <= 10 OR
  `minutes` right 18/29 -> >= 22) AND mean >= 0012 - 0.5 AND neither half more than 1.0 below AND repairs <= 7 + 2 AND
  asks <= 44 + 10. Otherwise DROP, no second try. A KEEP goes on to the four-fold test (per-fold drills).
- **Pushed** `datne11/lifemate-drills-fold0` v2 at 13:09 GMT+7 (v1 at 13:07 stopped within a minute: push options
  were placed after the kernel name). RUNNING; both copies encode the same 1,716 main conversations and 1,052 notes as
  0012, plus 600 drill packs (15.6 % of the main tokens per epoch); 1,271 steps (0012: 1,121). Expected end ~00:00
  13 Nov (training ~10.4 h + scoring ~0.6 h).

### Step 4, folds 1-2: drill types weighted by the model's own errors (12 Nov 2026, 16:30 GMT+7, before any run)

- **Why (user's request):** money and ids are already right 97-100 % of the time (0012 on the 386, right tool
  called: ids 304/313, money 20/20), date/time 80.6 %, other numbers 76.9 %, minutes 72 %. Equal-effort drills spend
  training time on what the model already knows.
- **Method:** `scripts/drills/error_mix.py --out mix.json RUN_DIRS...` counts wrong values per type (datetime, date,
  hh:mm, minutes = minutes/delay_minutes/hours, money = amount, number = other numbers, id) where the prediction
  called the gold tool; weight ∝ wrong count, floor 0.05 per type, normalised. `drills.set_mix` maps types to
  generator families (`CATEGORY_FAMILIES`; datetime = clock .7 / relative .15 / read-then-write .15; money and
  number are the amount family split by kind). `make_drills.py --holdout cv:K --mix mix.json --n 2500`.
- **No leakage:** the mix for fold K comes only from the out-of-fold runs of the other folds (fold 1: folds 0, 2, 3;
  fold 2: folds 0, 1, 3); the all-data mix from all four. The holdout texts are used only for 8-gram rejection, as
  before. Fold 0 (`drills_fold0.jsonl`, fixed mix) is unchanged and stays the screen.
- **Generator changes (gate unchanged):** a trial mix from 0012 alone (datetime .29, date .22, hh:mm .05, minutes .14,
  money .05, number .11, id .14; illustration only) failed on folds 1-2: D2 (amounts < 1,000 / < 10,000 in foreign
  currency, +3..6-day noon times), D5 (nhé, giúp, digit shares of small types: random draws on ~30 cases), D8 (bare
  "chủ nhật" on Thu 2026-10-01 read as the Sunday after next in train_0701, gold 2026-10-11). Fixes: currency weight
  7 -> 15 within money; one more "nhé" in northern endings; digits-or-words by error diffusion per unit
  (`drills.use_digits`, exact share over a run, random phase); `DIGIT_SHARE["phút"]` .68 -> .58 (pool share .41-.53
  across folds); helper-word frames in moves, pick-ups and transfers; 2.5 and 3.5 million amounts; bare "chủ nhật"
  left out of weekday drills and out of the D8 weekday check (train gold reads it both ways). Trial mix now PASSES
  D1-D8 on folds 0, 1 and 2 (fold 3 still fails D3 money "nghìn" form and D5 triệu; fold 3 is not needed tonight).
  `drills_fold0.jsonl` was built before these changes and is left as it is.
- **Runs (planned):** `scripts/plans/drills_cv1.json`, `drills_cv2.json` = the cv1/cv2 baseline plans
  (`cv1_aux.json`, `cv2_aux.json`) + `--drills drills_cvK.jsonl`, same `--max-hours 10.0`, same scoring
  (`cvscore:K`, lookup 10), eval dir `drills_eval`. acc8 / acc9 tonight after the folds 1-3 baselines end.
- **Rule (fixed now):** the four-fold rule of improvment_plan2.md section D judges D *with* the error mix on folds 1-3
  against the cv baselines (`cv1-aux`, `cv2-aux`, `cv3-aux-b`), with fold 0 (fixed mix) as the screen. If fold 0 keeps
  D (00:30) and folds 1-2 then lose, the all-data copies use the fixed mix. A fold-0 DROP stops both fold runs.
- **Change of timing (16:15):** instead of waiting for folds 1-3 tonight, the fold 1/2 mixes come from 0012's run on
  the 386 (fold 0), with the samples that also belong to the target fold left out (`error_mix.py --exclude cv:K`;
  the 386 share 53 samples with fold 1, 28 with fold 2). Still out of fold, one run instead of three; the 5 % floor
  holds. Mix fold 1: datetime .315, date .227, hh:mm .045, minutes .122, money .045, number .122, id .122 (wrong
  values 18/13/0/7/0/7/7); fold 2: .292/.240/.045/.154/.045/.103/.120. The all-data mix still uses all four folds.
  Files `src/lifemate/drills_cv{1,2}.jsonl` (+ `_gate.json` PASS D1-D8, `_mix.json`), 502 / 496 packs of 2,500 drills,
  verify 0 failures; md5 2233f3b4…, 5fd6d64b…. Code uploaded to acc8 and acc9 (listing checked).
- **Pushed 16:19, both RUNNING:** `vhiminh/lifemate-drills-cv1` (acc8), `chngque/lifemate-drills-cv2` (acc9), first
  push each, `--hours 12 --deadline-hours 11.6`. Expected end ~03:30-04:30 13 Nov. If the fold-0 screen DROPs at
  ~00:30, both are stopped.

## Is the agent under-trained? Scan of every agent training run on main and acc2-acc6 (12 Nov 2026, 17:00 GMT+7)

- Kernels listed on all six accounts; every agent training run is collected locally (`outputs/*/*.log`). Training loss
  by epoch window (scan script in the session scratchpad; main-task loss only for w1-llm / w2-e1e2 / final-soup3, mixed
  with side-task loss for notes-aux / view-full-r2):

| run | .1-.3 | .3-.5 | .5-.7 | .7-.9 | .9-1 | 1-1.1 | 1.1-1.3 | 1.3-1.5 | 1.5-1.7 | 1.7-1.9 | 1.9-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w1-llm (full2) | .190 | .163 | .155 | .128 | .130 | .072 | .062 | .058 | .057 | .054 | .052 |
| w2-e1e2 (E2) | .180 | .166 | .140 | .116 | .111 | .057 | .058 | .054 | .048 | .047 | .052 |
| final-soup3 | .208 | .186 | .159 | .148 | .137 | .082 | .075 | .076 | .069 | .068 | .063 |
| notes-aux (0012) | .372 | .325 | .290 | .263 | .258 | .217 | .198 | .201 | .177 | .160 | .185 |
| view-full-r2 | .315 | .276 | .261 | .246 | .217 | .186 | .186 | .166 | .141 | .157 | .140 |

- Reading: in epoch 1 each conversation is new, so its loss is an unseen-data loss; it still falls at the end of
  epoch 1 (.155 → .130). At the start of epoch 2 the loss halves at once (.130 → .072) and then stays flat: the model
  recalls conversations it has seen once (memorisation), it does not keep learning the task. A third pass would push
  the seen-data loss down further, with little sign that the unseen-data loss would follow.
- Validation evidence so far: 0.81 epoch with the rate not decayed (`fold_dn`, 58.08) → 2.0 epochs (62.26 / 62.94 /
  62.34 over three runs): +4. Never tested above 2 epochs. Speech: 5 → 10 epochs gave 8.87 → 8.71 % WER (saturated).
- Not yet measured: the slope between 1.0, 1.5 and 2.0 epochs on validation. The 1.0 and 1.5 snapshots of `fold2`
  are still in `dangvudinh/lifemate-w1-llm`'s output (checked 17:00).

## Plan 3: new data as the only improvement (12 Nov 2026, 18:30 GMT+7)

The user's decision: no more method experiments; Fri 13 Nov builds data, Sat-Sun uses acc2-acc9 (240 GPU h), main is
kept for the final run and Docker. Plan in `improvment_plan3.md`: data types T1-T7 (numbers; real other-reading
variants and synthetic hearing noise; tool choice over 181 tools; ask pairs; out-of-scope; public-only-app synthesis
from the catalog only; Gemini paraphrases) with gates G1-G7; continuation of existing adapters (`--init-adapter`),
3.0 h stages; Friday fold-0 pilot A / A' / B (rules fixed in the plan, section 4); Saturday 32 chains × up to 4 stages
from aux-full4; stage 3-4 and final-model rules fixed in section 5.

- 12 Nov 22:00, plan 3 revised (sections 3-8 of `improvment_plan3.md`): the 32 chains that each saw ~16 % of the new
  data and were averaged once at the end are dropped; averaging models trained on different data for thousands of steps
  without syncing dilutes what only a few of them learned, and soup is only proven for copies trained on the same data
  (aux-full4). Now one model per account on both T4s (DDP, global batch 4 as before), one pass over all new data
  (~21k items, ~34 M tokens, + 20 % real replay) in 3 chained sessions with full resume state; 8 models (2 per aux-full4
  copy, own seed/order), soup of 8 on main. Training window Sat 07:05 → Mon 06:00; ~28.2 h quota per account. Friday:
  DDP check (parity, ≥ 1.8× speed, resume), then the fold-0 pilot A / A' / B as a scaled copy (m1, m2 × 1.5 h DDP on
  one slice, soup). Rules: midpoint public of acc2's model < 67.71 stops all; ship the soup if public ≥ 69.22. Fallback
  if DDP fails: 16 single-GPU models on the best half of the data.

### Plan 3 data, 12 Nov evening: T3, T6 and gate G1-G7 (scripts/p3/)
- T3 `make_t3.py`: tool-choice packs (first tool of real/synthetic requests in a real context, ~16 % "none"); rare tools
  topped up with noisy gold hearings and drawn in contexts that install them; "none" drills taken from tools with most
  requests left. 494 packs / 2,714 drills, 84 tools, each ≥ 5, top 4.4 %.
- T6 `make_t6.py`: make_synth.py with seed 7, 45 per scenario → 2,115, 2,051 after dedup against the bundled 564; numbers
  rendered per unit as avg5 writes them (`asr_numbers`, drills.DIGIT_SHARE), then T2b noise.
- Gate `data_gate.py`: row gates G1 (schema + replay on train ToolEnv), G2 (exact string args heard), G5 (tool names,
  validation sources), G6 (per-sample duplicates); file gates G3, G4 (vs avg5 readings), G5 8-gram overlap ≤ real
  fold-0 train (10.9 %), G7. Thresholds set after measuring (see improvment_plan3.md §2 "Kết quả thật"). All files pass.
  Kept: T2a 4,580, T2b 2,942, T3 494, T4 113, T5 395, T6 2,051 (full); ≈ 19.8 M tokens (≈ 2,050 per conversation).

### T7 done, 12 Nov evening: Gemini rewordings → conversations (scripts/p3/make_t7.py)
- User ran all 155 agy/Gemini batches (no quota hit). `collect` kept 2,964/3,090 variants (95.9 %): dropped lost-number
  77, new-number 37, same-as-source 19, lost-anchor 9, app/tool word 2, length 2.
- `make_t7.py`: each kept variant is one conversation of its sample — latest request = the variant heard through T2b
  noise (numbers first written as the speech model writes them), restated to the clean variant (train sets audio_text as
  the restatement target), gold calls/results and history unchanged. 2,962 full / 2,225 fold0 pass the gate, 6.1 M tokens.
- Gate change: T7's requests are Gemini spoken-style rewordings with a polite particle ~99 % vs train's ~79 %. Text is
  not Claude's to edit (only whole variants droppable) and nearly all are affected, so G4 reports the particle share for
  T7 and keeps in_vocab + per-unit number mix hard. T3 now excludes paraphrases (tool choice needs real hearings), back
  to a clean G4. All plan-3 files pass: T2a 4,580, T2b 2,942, T3 499, T4 113, T5 395, T6 2,051, T7 2,962 (full);
  ≈ 25.9 M new tokens, ≈ 28.4 M with T1.

### Phase 0 done: four-fold aux baseline (12 Nov 20:55 GMT+7)
- Collected `datne11/lifemate-cv1-aux`, `vhiminh/lifemate-cv2-aux`, `chngque/lifemate-cv3-aux-b`: COMPLETE, every train
  and infer exit 0 (train 497-546 min per copy, scoring 18-20 min), all 387/386/386 samples scored.
- `scripts/compare_cv.py` over folds 0-3 (fold 0 = 0012 `outputs/notes-aux/aux_eval`), 1,545 samples:

| | all | unseen apps (n=633) | random (n=912) | fold 0 | fold 1 | fold 2 | fold 3 |
|---|---|---|---|---|---|---|---|
| aux recipe | **69.35** | 57.62 | 77.49 | 71.57 | 70.26 | 68.42 | 67.14 |

- Fold 0 (the 386 holdout used so far) is the easiest of the four: the old 71.57 overstated the recipe by ~2.2 points.
  The four-fold mean is the reference for every later validation comparison (ledger `cv4-aux-baseline`).
- Drills screens still RUNNING at 20:55: `drills-fold0` step ~1,020/1,271 (ETA ~23:00-23:30 incl. scoring),
  `drills-cv1` ~600/1,137 and `drills-cv2` ~600/1,136 (ETA ~01:00-01:30 13 Nov). Judged against folds 0-2 of this table.

### 13 Nov 00:10 GMT+7: step 4 drills screen (fold 0) result: DROP

- `datne11/lifemate-drills-fold0` COMPLETE, collected to `outputs/drills-fold0/`; `scripts/review/drills_check.py`
  against 0012 (same 386 ids): mean 69.65 vs 71.57 (-1.92, 95% -5.11..+1.24); random half 73.39 vs 76.97 (-3.58,
  -7.15..-0.09); held-out apps 65.53 vs 65.63 (-0.10). Target moved: `minutes` right 18/29 -> 23/29 (number/date first
  errors 16 -> 16: 6 fixed, 6 new); asks 44 = 44; repairs 4 vs 7. Bucket A -5.45, B -2.67, C -0.43.
- Checks: target yes, mean >= 0012 - 0.5 **no**, random half >= -1.0 **no**, held half yes, repairs yes, asks yes.
  **DROP** by the pre-set rule (no second try). The drills teach the minutes but cost the random half.
- `drills-cv1` (acc8) and `drills-cv2` (acc9) keep running (ETA ~01:30): they cost no quota planned elsewhere and
  show whether the fold-0 loss holds on other folds (four-fold baseline 69.35: folds 1/2 at 70.26/68.42).

### 13 Nov 01:10 GMT+7: plan 3 data fixed (copy cap, T8, T9 start, review loop); agy quota exhausted

- **Finding (12 Nov 23:50, measured on `outputs/p3/gated/`):** 92 % of the new rows (T2a/T2b/T7/T4/T5) reuse a train
  sample's situation, and T2a/T2b/T7 keep its exact gold calls: each train sample came back ~7 times (max 12) with the
  same answer, after aux-full4's two epochs, which the 12 Nov loss scan reads as memorisation. "none" share 9.7 % vs 7.2 %
  in train; T3 packs 14 % "none".
- **Fixes (scripts/p3/):**
  - `make_mix.py`: at most 4 same-answer copies per train sample (avg5 reading first, then Gemini rewordings, then T2b,
    then other readings); T8 at most 6 per source; T5 trimmed so "no call" ≤ train + 1 point. Writes
    `outputs/p3/final/<type>_<pool>.jsonl` + `mix_report.json`.
  - `make_t3.py`: out-of-scope request in 35 % of packs (was 60 %) → 11 % "none" drills.
  - **T8 (`make_t8.py`, new answers):** one value said in a real request changes: a named record (contact, device,
    event, chat, beneficiary, book...) becomes another record of the same list and type, or a said integer gets another
    value of the same roundness (degrees 16-30, percent in tens). The changed call chain is replayed on the sample's train
    state; dropped when a write's outcome changes, a later argument copied a result value that changed (a converted
    amount), the request has a condition/threshold word (number swaps), the record is stateful under a condition, or the
    new record is named in the history. 901 swaps from 186 samples; Gemini reworded 520 of them (52/91 batches before the
    quota), the rest keep the substituted text. Numbers are written as the source's own avg5 reading writes them.
    Gate: G4 digits gap first 0.168 (fail: global digit shares on number-heavy sources) → 0.047 with per-source shares.
  - **T9 (`make_t9.py`, new answers):** Gemini writes new requests + calls inside a real train state (apps' specs, app
    data, three real examples of those apps); a blind second Gemini pass must give the same calls; replay must run, every
    id must come from an earlier result, said day/clock must match the ISO times. Pilot 8 batches: 23/32 kept (72 %).
  - `agy_review.py`: review loop (Gemini judges "same request?" for every T7/T8 rewording, flagged ones rewritten with the
    reason, re-reviewed). Not run: quota.
- **agy quota:** "Individual quota reached ... Resets in 162h" at 00:58 (after ~52 T8 batches + 9 T9 batches + pilot);
  resets after the competition. T9 (1,545 batches) and the review loop wait for another Gemini route.
- **Gate after fixes (`data_gate.py`, T8/T9 added; Gemini-text particle share reported for T7/T8/T9):** all files pass.
- **Final mix (full):** 9,792 rows, ≈ 16.3 M tokens (chars/2.37), 4,748 distinct answers; copies per sample: 4 for 1,487
  samples; ask 12.9 % / none 8.3 % (train 14.0 / 7.2). Fold 0: 7,855 rows, ≈ 12.5 M tokens.

### 13 Nov 01:40 GMT+7: agy account 2 — T8 complete, review round 1 at 45 %; quota again

- Account 2 (logged in by the user 01:20) gave 69 calls ≈ 1.77 M agy tokens before "Individual quota reached" (account
  1: 230 calls ≈ 2.53 M). Calls are now larger (T8 25 requests, review 40 pairs); T8 calls averaged ~39 k tokens.
- **T8 done:** all 901 swaps have Gemini rewordings (1,802 variants); 890 rows use a Gemini text, 11 the substitution.
- **Review round 1** (`agy_review.py`, 53/119 calls): 2,120 T7 variants judged, **130 "different" (6.1 %)**, e.g. "nhắn SMS"
  → "nhắn tin" (channel lost), Zalo dropped, "lưu trữ" (archive) → "lưu", message content dropped, an action added
  ("bật" before "giảm"). Flagged variants are dropped (no rewrite yet); 2,646 variants (rest of T7 + all T8) not yet
  reviewed.
- Rebuilt T7 (2,834 → gate 2,832) and T8 (900), regated (all pass), remixed: full 9,774 rows ≈ 16.25 M tokens,
  4,753 distinct answers, ask 12.9 % / none 8.3 %.

### 13 Nov 02:00 GMT+7: drills folds 1-2 done → drills hurt on average; T1 left out of plan 3

- `vhiminh/lifemate-drills-cv1`, `chngque/lifemate-drills-cv2` COMPLETE, collected to `outputs/drills-cv{1,2}/`; each
  against its own fold baseline (`outputs/cv{1,2}-aux/aux_eval`, same recipe without drills), paired bootstrap:
  | fold | baseline | + drills | gain (95 %) |
  |---|---|---|---|
  | 0 | 71.57 | 69.65 | -1.92 (-5.11..+1.24) |
  | 1 | 70.26 | 68.16 | -2.10 (-5.02..+0.79) |
  | 2 | 68.42 | 68.43 | +0.01 (-2.95..+2.96) |
  | mean | 70.08 | 68.75 | **-1.34** |
  Fold 1: unseen apps (bucket C) -4.94, repairs 12 vs 5; fold 2 flat. Number/date first errors 9 → 8 and 8 → 5 (small).
- **Decision:** the drills never gain on any fold and lose 1.3 on average, so **T1 (number drills) is not in plan 3**
  (plan's DROP branch had kept 1,000 packs; three folds now say no). Same lesson for T3's pack format: keep it small
  (2.3 % of tokens).

### 13 Nov 02:10 GMT+7: review loop complete (agy account 3); final plan-3 data

- **Review loop done** (`agy_review.py`, accounts 2-3): all 4,766 Gemini rewordings (T7 2,964, T8 1,802) judged:
  304 "different" (6.4 %); Gemini rewrote them with the reason, 274 rewrites passed round 2 (17 still different,
  dropped). 4,694 (id, style) variants usable. Spot check of round-2 rewrites: meaning kept.
- **T9:** 37 conversations kept (19 batches written, 12 judged) before account 3's quota (02:02); yield ~60 %.
- **Gate:** every file passes G1-G7 (full and fold 0).
- **Final mix** (`outputs/p3/final/`, `make_mix.py`, cap 4 same-answer copies): full 9,814 rows, **18.39 M Qwen tokens**
  (`scripts/p3/encode_check.py`: every row encodes, 31 rows > 3,700 tokens are skipped by train), 4,770 distinct
  answers, ask 12.9 % / none 8.3 %; fold 0: 7,874 rows, 14.5 M tokens.
  | type | T2a | T2b | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
  |---|---|---|---|---|---|---|---|---|---|
  | rows (full) | 1,078 | 2,076 | 487 | 113 | 288 | 2,051 | 2,948 | 736 | 37 |
- **Size vs the 2-day window:** 18.4 M + 20 % replay ≈ 23 M tokens per model. One T4 trains ~0.9 M tokens/h, so one
  model per GPU (plan section 8's 16-model form) runs ~25 h; a 2-GPU DDP model would finish in ~14 h.

### 13 Nov 10:00 GMT+7: review of the plan-3 data and of the kernels finished 12-13 Nov (CPU only)
- No kernel running on any account. Finished and collected: cv1-aux/cv2-aux/cv3-aux-b (phase 0, 69.35), drills-fold0/
  -cv1/-cv2 (DROP, -1.34), nbest-check/vote-check (DROP). GPU left this week (resets Sat 07:00): main 0.5, acc2 6.1,
  acc3 2.0, acc4 1.9, acc5 5.0, acc6 7.1, acc7 10.1, acc8 12.0, acc9 11.8 h.
- `outputs/p3/final/*_full.jsonl`: 76.5 % of tokens (T2a+T2b+T7) keep a train sample's gold calls (new hearing or
  rewording); ~23 % carry new answers (T6 9.9 %, T8 7.9 %, T3 2.3 %, T5 1.9 %, T4 1.2 %, T9 0.2 %). T6: 2,051 distinct
  texts but 48 distinct call-name sequences; 1,964 rows use the 11 public-only apps.
- Tool coverage vs the public catalog (122 tools): train gold calls use 87, the new data 121 (34 not in train); only
  `recipes.get` never appears as a gold call.
- Not yet run: the DDP check (4a) and the fold-0 pilot A/A'/B (4b); `p3_chain.sh` not written.

### 13 Nov 12:30 GMT+7: T9 on agy account 5 (run by Claude at the user's go), final mix with T9
- agy account 4 (10:44): 403 "no valid license", unusable. Account 5 (10:56): 1-batch test ok; the user then let Claude
  run agy ("cứ làm đi tôi bị ban cũng không sao"). Loop of 10-batch chunks (write, then blind judge) 11:00-12:27, no quota
  hit, stopped at the 330-batch target.
- `make_t9.py collect`: 1,708 kept of 2,604 requests (65.6 %): judge differs 577, question 145, names 124, write
  not 27, time 10, duplicate 9, ask 2, id 2; 122 tools; top contacts.search 319, contacts.update 147. fold 0: 1,270.
- Gate G1-G7: every file passes (T9 full in_vocab 0.983, digits gap 0.081, particle 0.93 reported as Gemini text).
- Final mix (`make_mix.py`): full 11,592 rows, **21.0 M Qwen tokens** (`encode_check.py`, 0 errors, 31 rows > 3,700
  skipped), 6,548 distinct answers (was 4,770); T9 8.8 % of tokens. ask 10.8 % / none 7.9 % (train 14.0 / 7.2): T9 has
  no asks, so the new data asks less than train (watch: the agent already under-asks, WSP notes). fold 0: 9,213 rows,
  13.8 M chars-tokens.

### 13 Nov 12:35 GMT+7: plan 3 smoke test of the weekend training path (DDP + resume), acc3
- Why: `ddp.py`/stream training and resume were only tested on CPU; Saturday runs them on 8 accounts at once.
- Code: `train --stop-step N` (stream mode: end the session after step N, state saved; CPU test added, 7/7 pass);
  `lifemate.p3_check` (rel = ||W_a - W_b|| / ||W_b - W_init|| over the LoRA tensors).
- Upload from this machine runs at ~36 KB/s (285 MB to acc7 would take ~2 h; stopped), and acc3 refuses new datasets
  (403 on CreateDataset), so the smoke runs on acc3 (has 0012 m1/m2 in `lifemate-aux-adapters`, medium readings in
  `lifemate-asr-exp7`) with `--extra` = t3/t4/t5/t9 full files carried in a version of acc3's `lifemate-code`.
- Kernel 1 `chmchm1201/lifemate-smoke1` (pushed 12:56) (plan `scripts/plans/p3_smoke1.json`, one chain on both T4s): Saturday's recipe
  (aux recipe args + `--init-adapter` 0012 m1, lr 1e-4, `--extra` t3/t4/t5/t9, seed 2026) run as
  (1) one GPU to step 40, (2) DDP to step 40, (3) DDP stop at 20, (4) DDP resume from (3) to 40, (5) p3_check.
  Kernel 2 `smoke2` (`p3_smoke2.json`) attaches kernel 1 and resumes `auto:part` to step 25 (cross-session path).
- **Pass rules (fixed before the run):** every step exits 0; one vs two: logged loss at steps 1/20/40 within 2 % and
  rel < 0.10; speed: DDP minutes per step <= one-GPU / 1.8; resumed vs straight DDP: rel < 0.10, sessions started at
  0 and 20, 40 steps; RSS never forces more than 1 restart per run; kernel 2 logs "resumed from .../part: step 20" and
  ends at step 25. Fail on DDP (parity or speed) → plan section 8 fallback (single-GPU models); fail on resume → fix
  before Saturday.
- **smoke1 result (13 Nov 13:50, COMPLETE, `outputs/smoke1/`):** all 5 steps exit 0 (22.8 / 12.5 / 6.8 / 7.0 / 0.1 min).
  | check (rule) | one GPU | DDP | DDP stop 20 + resume | verdict |
  |---|---|---|---|---|
  | loss step 1 / 20 / 40 (within 2 %) | 0.0840 / 0.1924 / 0.1313 | 0.0841 / 0.1896 / 0.1321 | – / 0.1896 / 0.1326 | pass (max 1.5 %) |
  | minutes for 40 steps (DDP ≤ one / 1.8) | 19.0 | 11.36 (1.67×) | 5.7 + 5.8 | **fail** (1.67 < 1.8) |
  | rel weights vs DDP straight (< 0.10) | 0.366 | – | 0.219 | **fail** |
  | resume (sessions 0 and 20, 40 steps) | | | started 0, 20; resumed at item 80 | pass |
  | RAM (≤ 1 restart) | RSS 2.4 GB | 2.4 GB | 2.5 GB | pass |
  Throughput: one T4 0.83 M tokens/h, DDP 1.34 M tokens/h; peak GPU 13.0 / 12.4 GB. The part run repeats the DDP
  run's losses to 4 digits (0.0841, 0.1896), yet resumed vs straight is rel 0.22: a save/load alone moves the weights
  that far, so rel measures GPU non-determinism amplified by Adam's early sign-like updates (v ≈ 0 for weak-gradient
  entries), not a DDP error; the 0.10 threshold was set without a measured noise floor. By the pre-set rule the DDP
  check FAILS (speed, rel); the decision goes to the user (see below).
- **smoke2 result (13 Nov 13:57, COMPLETE, `outputs/smoke2/`):** attached `chmchm1201/lifemate-smoke1`, found
  `/kaggle/input/notebooks/chmchm1201/lifemate-smoke1/part/state.pt`, resumed at step 20 / item 80, stopped at step 25,
  exit 0 (4.3 min incl. model load); sessions [0→20, 20→25]. Cross-session resume: **pass**.

### 13 Nov ~14:40 GMT+7: plan 3 final: 14 single-GPU models, soup 14 (`plan3_final.md`)
- The user chose option 2 over DDP: one model per T4, a model that runs out of an account's quota moves its state to
  another account. 7 pairs P1-P7 on acc2-acc8 (14 T4 in parallel), tails on acc8/acc9/main, done Sun ~23:20; soup of
  every model with >= 90 % of the pass. Each model: 21.0 M new tokens + 20 % replay ≈ 26.3 M, ~31.7 h on one T4
  (smoke1 rate 0.83 M tokens/h). Starts: aux-full4 s2026/s2027/s2028/s2029, seeds 3001-3014.
- Tonight's fold-0 pilot A / A' / B (acc8 / acc9 / acc7) keeps plan 3's rule (best of A, A' >= 72.57, >= B + 0.5,
  random half >= 75.97, asks 44 ± 10), single-GPU m1/m2 per branch, ~2.0 M token slice; also measures the real
  tokens/h. Mid-run (67.71) and final (69.22) public rules unchanged.

### 13 Nov ~15:30 GMT+7: T8 time swaps (user's question: why not more T8?)
- T8 was limited by eligible samples (186 of 1,545). New `make_t8.py prepare-time`: for samples with no entity/number
  swap, one said clock hour ("7 giờ", "7h30", "bảy giờ", "tám rưỡi", "19:00"; with several clocks only one whose hour
  mod 12 is unique and matches exactly one ISO value) moves to another hour of the same part of day (sáng 5-11, trưa,
  chiều 13-18, tối 18-23; ±4 h; future stays future); the matching ISO argument and the other times of the same call
  (an event's end) move by the same hours; replayed on the train state (same outcome, no stale copies). Skipped: "nếu",
  "kém", relative times ("muộn hơn một tiếng", "một tiếng trước": no ISO equals the said hour), clock also in history.
  Text by substitution only (no Gemini). 590 swaps from 155 samples (8 random + 7 "rưỡi"/multi-clock checked by hand:
  all right). Skips among the 318 candidates: no clock in the latest request 139, nếu/kém 30, 2+ clocks 11, relative 6.
- Gate: all pass (t8_full 1,490 kept). Mix: T8 736 → 1,326 rows (cap 6 per source); full 12,182 rows, **22.2 M Qwen
  tokens**, 7,138 distinct answers, ask 11.8 % / none 7.5 %. Per model ≈ 27.8 M with 20 % replay ≈ 33.5 h on one T4:
  over the 32 h of plan3_final unless the pilot drops T7 or replay goes to 0.15 (plan rule: set before Saturday).

### 13 Nov ~16:00 GMT+7: T7 review → filler-only rewordings dropped; pilot A' = A without T7
- T7 vs its source (word diff): real rewording (> 3 content words changed) 1,489 (50.5 %), small (1-3) 1,059 (35.9 %),
  only particles/fillers/forms of address 400 (13.6 %); median 1 − similarity 0.19. T7's task mix equals train's
  (×1.9 per sample: act 78.4 / ask 14.1 / none 7.5 %, calls 0-4+, history 66 %, all 46 apps, styles 996/987/965).
- User: drop the filler-only ones (`make_t7.fillers_only`): T7 2,951 → 2,548. Pilot branch A' changed to "A without
  T7" (`plan3_final.md` §3), so the pilot measures T7 alone; A' >= A drops T7 for the weekend.
- Side effect found: `make_mix` fills the freed copy slots (cap 4 per sample) with T2a/T2b (T2a 1,078 → 1,193, T2b
  2,076 → 2,244), so tokens fell only 22.2 → 22.0 M. Cap 3: T2a 1,027, T2b 981, T7 2,548, 10,636 rows. Decision with
  the T2b review.

## 13 Nov (afternoon): T7 review, five fixes, data rebuilt (cap 3)

Fixes decided with the user after the T7 generalisation review; each with its check and the result.
1. **Label capitals** (`common.match_case`, used by `make_t7`/`make_t8` build): a string argument copied into a
   rewording with the label's capital in mid-sentence goes back to the request's casing. Check: rows whose variant has
   a mid-sentence label capital the source said lowercase. T7 187 → 2 (both at sentence start, correct), T8 81 → 0.
2. **Verb-changed rewordings** (`scripts/p3/verb_review.py`, Gemini via agy, one narrow question: "does B need a
   different action than A?"): 301 flagged by verb group (play/add/off/del/move/send/call/create) → 297 same,
   **4 different, dropped**. Most flags were synonyms (ghi/lưu, mở/tạo phòng họp, lấy/đặt vé). Kept although doubtful
   on reading: "lấy tập 12 …" → "mở tập 12 …" (queue vs play), "thêm hẹn …, không thì để bốn giờ" → "… chuyển sang bốn
   giờ"; not hand-filtered.
3. **Overdone regional style** (`make_t7.overdone`): regional markers (giùm, tui, coi, nớ, mô, nghen, …) per request
   are 0/1/2/3/4 in 72/17/8.5/2.1/0.4 % of real train requests, 4+ in 6.9 % of T7 variants. Dropped: 4+ markers, or 3+
   more than the source (~355 variants). T7 markers now 0/1/2/3: 964/562/573/90. Not fixed: 99 % of T7 rewordings end
   in a particle (train 79 %), a Gemini habit; text may not be edited, so it stays (gate reports it).
4. **Realistic hearing noise** (`common.RealNoise`, `real_noise_from`; `src/lifemate/noise.py` untouched): only
   confusions that change a word (no particle↔particle, tone-mark placement, tôi/tui, dùm/giùm, filler drops), and the
   number of such errors per latest request drawn from the real avg5 distribution of the same kind: 0/1/2/3/4/5+ =
   60.0/23.6/10.4/3.7/1.5/0.8 %. T2b: ≥ 1 error, **1 variant per sample** (1,545 rows; word edits 1/2/3/4+ =
   907/409/146/83). T7: 0 included. T8 keeps the old noise (not part of the fix).
5. **Pilot rule added before the run** (`plan3_final.md`): held-out-apps half (184) ≥ 64.63 (0012 65.63 − 1.0).

Rebuilt: T7 2,548 → **2,189** rows (fold 0: 1,648), T8 1,491 (time 590), T2b 1,545. Gate (`data_gate.py`): every file
passes. Mix (`make_mix.py --cap 3`): full **10,544 rows, 18.84 M Qwen tokens** (`encode_check.py full`, 0 errors, 25
rows > 3,700 skipped by train), was 12,065 / 21.99 M at cap 4; type shares T7 29 %, T2a 16 %, T8 15 %, T2b 13 %, T6
10 %, T9 10 %; asks 11.3 % (train 14.0 %), no call 7.6 % (train 7.2 %). Fold 0: 8,413 rows. With 20 % replay one
model is ~28 h of one T4 (was ~33 h). Pilot slices (A, A' = A without T7) must be cut again from this mix.

### 13 Nov: second T7 review (are the problems gone?)

Checked on `outputs/p3/final/t7_full.jsonl` (2,189 rows) against the 1,545 real train requests:
- Meaning: every usable T7 variant has a Gemini "same request" verdict from the review loop (2,951/2,951; the 168
  rows without a key are only texts changed by the casing fix). Plus the verb re-review above.
- Surface statistics match real requests: length (median 23 vs 22 words, p90 35 vs 34), mid-sentence capitals per
  request 3.37 vs 3.35, first words, no duplicate variants, 1-2 variants per source, styles Bắc/Trung/Nam 826/706/657.
- **New problem found and fixed:** Gemini places tone marks the old way (hòa, hóa, xóa, khỏe; 189 tokens) where the
  gold requests and the speech model write hoà, hoá, xoá, khoẻ (>= 90 %), and labels name devices "Điều hoà" (529
  times): a model that restates "điều hòa" can copy it into an exact argument. `common.match_spelling` (code, spelling
  only, in `make_t7`/`make_t8`) moves them to the data's form unless the request or a call argument uses Gemini's form:
  T7 189 → 11, T8 → 12. T9 still has 33 (handle in the T9 review). Gate passes; mix unchanged (10,544 rows, 18.84 M).
- Left as is (low risk to calls, text may not be edited, dropping would cost hundreds of rows):
  - endings: 99 % of variants end in a particle (train 79 %); Bắc variants end in "ạ" 39 % of the time (train < 2 %);
  - the speaker switches region between history and latest request in ~3 % of rows (T↔N 68);
  - over-used words: tiện, trễ, liền, tui (2-6× train);
  - 2 doubtful verb changes Gemini kept (log above).
- The remaining question, whether same-answer rewordings teach anything beyond memorising, is the pilot's job: A vs A'
  (A without T7) on 386 fold-0 samples, rules fixed in `plan3_final.md`.

### 13 Nov: T2b review → hearing noise v2 (per-word rates, per-request difficulty)

- Found: with noise v1 (k drawn from the real distribution, then forced onto any request, >= 1 for T2b), errors on
  key words (gọi, nhắn, nhắc, tối/tôi, ví, mai, đặt, chuyển, ...) were 17.0 % of T2b errors against 10.6 % in real
  readings that have an error, per word 2-8x; 23.4 % of T2b rows had one (real 16.5 %). Cause: easy requests (only
  common words) were forced to carry errors, which then fell on their few common words; real readings rarely err there.
  History clips were also noised or shown as gold text (615 clips), never what the test shows.
- Fix (`common.RealNoise` v2, used by T2b and T7): each occurrence misheard with its measured rate (errors / seen + 1)
  times a per-request difficulty ~ Gamma(1.2) × 1.1, fitted so the count of meaningful errors per latest request is
  60.5/23.5/9.3/4.4/1.4/1.0 % (real 60.0/23.6/10.4/3.7/1.5/0.8). T2b: up to 6 simulations per sample, first one that
  changes the latest request and differs from the real readings is kept; history = real avg5 readings.
- Check after: key-word share of errors 12.4 % (real 10.6 %), rows with a key-word error 18.3 % (real 16.5 %). T2b
  keeps the samples real readings get wrong more often (real error rate of kept sources 43 %, left out 21 %).
  T2b 1,545 → **1,319** rows (226 easy samples get no hearing), fold 0 980.
- Gate passes; mix (cap 3): full **10,456 rows, 18.68 M Qwen tokens** (encode 0 errors), T2b 851 in the mix, asks
  11.2 %, no call 7.6 %.

### 13 Nov: T9 review → train-convention filter, value/tool caps, noise v2

- **Found (serious):** the scorer needs each call's exact key set, and T9's calls (Gemini writer and blind Gemini judge
  agree with each other, not with train's gold) fill optional keys train's gold leaves out: tasks.list status 98 %
  (train 0/14), bill_payment.list_bills type 89 % (0/112), calendar.list_events date_from/to 100 % (18/105),
  reminders.list date 100 % (2/11), banking.transfer note 97 % (1/82), alarm.create label/repeat (1/78, 0/78),
  ride_hailing.book payment, tasks.add priority, email.list unread_only, chat_ott.read_chat limit... A call key that
  train uses in < 20 % of that tool's calls (>= 5 train calls) appears in **31 %** of T9 rows against **4.7 %** of real
  train rows (T7/T8/T4 ~5 %, inherited from train; T6 2.2 %).
- Also: made-up phone numbers reused (0988776655 in 30 rows, 0988123456 in 23); tools piled up (contacts.update in
  8.6 % of rows, train 0.6 %; "đổi số điện thoại của ..." 76 openings); old tone-mark spelling (33); old noise.
- Fix (`make_t9.select`, in build; `t9/kept.jsonl` untouched): rows with an off-convention key left out (526); each
  phone-like value in <= 3 rows (82 out); each tool in <= max(3 %, 3x train share) of rows (123 out); spelling to the
  data's form; RealNoise v2. T9 1,708 → **977** rows (fold 0: 800), 0 off-convention rows, 106 tools, 307 sources.
- Left as is: T9 answers are simpler than train (1.68 calls per request vs 2.29; 3+ calls 5 % vs 41 %; no history;
  read-only 24 % vs 7 %); contacts.get (57 rows; train never uses it though installed in 887 samples, no conflicting
  evidence either). T9 is 7 % of tokens now.
- Gate passes. Mix (cap 3): full **9,723 rows, 17.6 M Qwen tokens** (encode 0 errors); asks 12.1 %, no call 8.2 %.

### 13 Nov: T6 review

- **Conventions:** fine. Tools also in train: only calendar.create_event location (45, the event venue from the ticket
  result; train fills location when a place is known, 3 of 4 such requests). Public-only tools: optional keys appear
  when the request says them (train_bus_tickets type "train" for "tàu", checkout address for "giao về nhà", payment
  when said, servings "cho bảy người", max_price "dưới …"); 31 % of calls use an optional key (train 28 %).
- **Text is templated** (make_synth.py, 47 scenarios): distinct trigrams per word 0.48 at 5,000 words (real 0.79,
  bundled synth 0.48); 58 % of requests open with a filler or call (Ờ/Này/Ơi/Trợ lý ơi/Bạn ơi/À; real ~10 %); shorter
  (12 words median vs 22), 1 call 45 % (train 24 %), history 5 %. Address clashes (the speaker uses for itself the word
  it calls the assistant: "tìm hộ em … nhé em"): **23 rows dropped** (`make_t6.address_clash`).
- Noise v2 and the spelling fix also applied. T6 2,051 → **2,028** rows (generator output unchanged, deterministic).
- Evidence on value: E2 (5 Nov, the same catalog-only method for the six held-out apps) gave +0.09 overall, held-out
  apps +1.91, random half −1.58, all inside noise; the starting adapters already trained twice on the bundled 564 of
  the same scenarios. Fold-0 validation has no public-only app, so T6's effect is only visible on public (the plan's
  mid-run public check guards it). Kept at its size: it is the only data on the 11 public-only apps.
- Gate passes; mix (cap 3): full **9,698 rows, 17.57 M Qwen tokens**.

### 13 Nov: T8 review → grounding checks (T8, T9), noise v2, overdone filter

- **Found:** (1) stale derived values: a number swap 158 → 237 cm left the note "Kiện hàng mẫu dài 237 cm (1,58 m)"
  (the conversion of the old value); the old checks only looked for the old value itself. (2) Unsourced ids: an entity
  swap whose old contact id came from the history (Emily Carter, searched in an earlier turn) put the new contact's id
  (c_8081, "Minh") in ewallet.transfer with no call returning it, which teaches inventing ids; the request still says
  "cô ấy quên" about the old person.
- Check (`common.ungrounded`): every number in a string argument, including the digits of ids, must appear before the
  call (shown texts, request, context, history, results of earlier calls; a call's own result echoes its arguments and
  does not count). Real train: 31 / 1,545 rows flagged (spoken amounts written as digits in messages, the checker's
  false positives); T8 rows are dropped only when the swap created the flag (source clean): **20 rows** (14 entity,
  6 number-type). Also T7's overdone-style rule on T8's Gemini rewordings: **54 rows**. Noise v2.
- T9: place arguments found nowhere before the call (addresses Gemini knew, e.g. "Bệnh viện Bạch Mai" →
  "78 Giải Phóng"; train has 13 such rows, 0.8 %): **12 rows dropped** (`common.unsourced_places`).
- T8 1,491 → 1,417 built (1,279 in the mix, t8-cap 6); T9 977 → 965. Left as is: number swaps inside a correction
  ("dài hai trăm ba mươi bảy chứ không phải tám lăm", the original corrected a digit swap) read oddly but stay valid.
- Gate passes; mix (cap 3): full **9,634 rows, 17.44 M Qwen tokens** (encode 0 errors), fold 0 7,808.

### 13 Nov: T2a review (no change)

- All five readings are out-of-fold and alike: meaningful errors per latest request avg5 0.66 (60 % none), medium10
  0.80, b 0.78, s2027 0.85, s2028 0.84 (medium, the replay's reading, 0.82); no reading is suspiciously clean.
- Every row's history comes from the same reading as its latest request (0 mixed); restatement target = gold text.
- Gate: 5,905 → 4,580 (1,177 duplicates of the replay's medium reading or of another reading, 151 lose an exact
  argument value). Mix (cap 3, priority avg5 → Gemini rewordings → T2b → other readings): 1,336 rows, 979 of them the
  avg5 reading the package hears; samples with no avg5 row have avg5 = medium (already in the replay).
- Plan 3 trains and scores on plain readings (not the view, `plan3_final.md`: view not confirmed on validation).
- Nothing to fix.

## 13 Nov 19:30 — Plan 3 data: every type re-reviewed by Opus twice, fixed, mix rebuilt (data frozen v3)

Design: four Opus reviews (first pass, 13 Nov afternoon: T2, T3/T4/T5, T6/T9, T7/T8), all fixes in code, then a second
Opus pass on fresh samples (seed 7, 30 per type) to check the fixes. Decision rule (fixed before): every type gets
TRAIN AS IS or its listed fix is made; every file passes gate G1-G7; asks <= train's 14.0 %, no-call <= train + 1 point
(8.2 %); at most 3 copies of one answer per train sample; encode_check 0 errors.

Fixes after the first pass (commit b74e440):
- T2: time and day words protected when a call has an ISO time; rows dropped when an exact integer or clock hour said in
  the request is gone from every shown text (`common.value_lost`); T2b noise once on the avg5 base when avg5 has no real
  error (no retries forcing errors onto verbs); T2a rows equal in words to gold or medium dropped; punctuation tidied.
- T3: an ask's app counts as needed; "none" only when nothing is doable (no contacts write, the contact itself not asked
  for); lookup drills skip contexts that add a sibling source; T4: twin relation from the found contact's class, titled
  or organisation names skipped, no re-ask after "bao nhiêu", time asks only with one time phrase; T5: no offers or
  asks for the removed app in the history, contacts writes kept out, {notes, tasks} a stand-in group.
- T6: no multi-param or quantity asks (train never has them), bus ask = date only, filler openers 67 % -> 14 %,
  particles unstacked, <= 25 rows per call sequence, prices with dots, "TP.HCM" said as "Sài Gòn" (train convention).
- T7/T8: `review_rules.py` (style and label rules, see 13 Nov T7/T8 entries). T9: (tool, key set) from train's gold,
  bare home/work routes and punctuation-led notes dropped. Mix: T5 trim formula; gate particle tolerance 2 SE for
  small files.

Second Opus pass: T2a/T3/T4/T5/T8 TRAIN AS IS (0 WRONG in 150 rows + 138 drills for T2-T5); fixes asked and made:
- T2b: offset words (tiếng, thêm, trước, sau, hơn, lên...) protected when a call has a time or an integer
  ("lên thêm hai nghìn" -> "lên hẹn"). T2a: rows whose latest request equals gold in words dropped (162 more).
- T4: query starting with a title ("Thằng Tí") skipped; twin ids shaped like the row's own ids. T5 <= 15 rows per app,
  T3 <= 12 "none" drills per app (smart_home was 16 % / 22 %).
- T6: closing particle redrawn from train's closings (hen 12.5 % -> 0.8 %, "nha/nhé em" 20 % -> 0.2 %), "rẻ nhất"
  with a tied lowest price (22) and trains to Cần Thơ/Đà Lạt (24) dropped, repeats and repeated no-call sentences cut.
- T7: Gemini changed the speaker's dialect in 27 % of rows; real dialect follows the profile city (train: Hà Nội Trung
  3/791, Cần Thơ Nam only, Huế Trung or none). New drops: dialect other than the source's, a dialect the city's speakers
  do not use (fires on 0.3 % of real requests), a second closing particle, a replaced self-pronoun; train_1679 (lost
  "ghi vô ghi chú"). The speaker's own helper word kept (giúp/giùm/dùm/hộ; added ones drawn from the city's train mix):
  giùm 39 % -> 22 % (train 13 %). T7 1,346 -> 685.
- T9: arguments put in train's key order (35 % of calls were alphabetical, a synthetic-only tell; now 0 calls differ),
  contacts lookups by a bare relation word ("vợ"), code values train never uses ("weekdays"), 10-digit phones (train
  always 11) and digit runs in speech dropped; closing redrawn (với 17 % -> 3 %); TP.HCM -> Sài Gòn. T9 873 -> 751.

Result (full / fold 0): T2a 2,300 / 1,667, T2b 487 / 358, T3 470 / 406, T4 38 / 33, T5 213 / 143, T6 1,092,
T7 685 / 527, T8 678 / 496, T9 751 / 610. Mix full 6,714 rows, **12.34 M Qwen tokens** (fold 0: 5,331 rows, 9.65 M),
encode_check 0 errors; every file passes G1-G7; asks 9.85 % (train 14.0 %), no-call 8.20 %; answer copies per sample
1: 209, 2: 235, 3: 931; 4,147 distinct answers in 6,714 rows (62 %, was 47 %). Token shares: T2a 45 %, T2b 9 %, T7 13 %,
T8 11 %, T6 8 %, T9 7 %, T3 4 %, T5 2 %, T4 1 %.
Plan effect: one pass + 20 % replay ≈ 15.4 M tokens per model, ~18.6 h on one T4 at plan3_final's rate (was 31.7 h):
the weekend schedule shrinks; the pilot slices (A, A' without T7) are cut from this mix. Watch the ask count in the
pilot (synthetic rows ask 8 %, T9 never asks; rule 1 already requires 44 ± 10 asks).
sha256 (first 16 hex): t2a d7a0bed29513fe13, t2b c95648c64034e565, t3 244c38104c9b93da, t4 476db2bc4757f868,
t5 68c81ea14f959740, t6 f25010fc4d4d44ec, t7 5ac1ebfc00ca160e, t8 c0c404348d8ba380, t9 5dcdc9ba70267b70 (full);
fold 0: t2a cf8eee49126395f1, t2b 1731dccae959b135, t3 3233e293263cc5d0, t4 3512cdb358a8e2b5, t5 959839108ce28663,
t6 ad7ffe14091d24df, t7 00e35f78e8379a40, t8 d0380c2aa8ffda04, t9 de70bf14478a25ec.
Decision: KEEP (data v3 frozen for the pilot and the weekend run).

## 13 Nov ~20:00 — Plan 3 data v4: third and fourth Opus passes, final verdict READY TO TRAIN (replaces v3 above)

Third Opus pass (fresh seed-13 sample + a code audit of the full mix against train) asked for five fixes, all made:
T8 time swaps saying "không giờ" for a 12:00 label dropped (2); T8 targets capitalised; T9 (tool, key set) must be in
train's gold (get_quotes + vehicle out); T7 regional words: a word not in the source and said by < 5 % of the profile
city's train requests drops the row (Hà Nội "nghe" 32.5 % -> 4.1 %, train 3.2 %), a closing particle added to a source
without one is removed, "giúp/giùm/dùm/hộ + pronoun" Gemini added to a source without one is removed (helper words
82 % -> 54 %, train 41 %); simulated readings end question-like requests with "?" at the real rate (a gold "." becomes
"?" 4 % for the latest request, 94 % for history turns; T6/T9 18 %, their texts never write "?"), T2b compares readings
without final punctuation; T9 "nhe" -> "nha", T9 rows with a regional word the city rarely uses dropped (94).
Fourth (final) Opus pass, seed 21: every fix verified on the full files with counts (0 midnight, 0 lower-case targets,
0 T9 key sets outside train's gold, 0 rare regional words in T7/T8), 0 WRONG in 20 rows per type; remaining gaps are
mild style (capitalised values mid-sentence in T8/T9 ~10 %, T6/T9 short with no history: structural, accepted).
Verdict: READY TO TRAIN.
Trainability (train.py's own loader and stream order, CPU): full 6,656 rows -> 2,080 steps at 4 items/step, fold 0
5,233 rows -> 1,636 steps, every new row exactly once, 0 fold-0 rows from the 386 validation samples (train refuses
them anyway); tests/test_stream.py 7 passed; gate G1-G7 all pass; encode_check 0 errors.
Result: mix full **6,656 rows, 12.30 M Qwen tokens** (fold 0 5,233 rows, 9.53 M); asks 10.1 % (train 14.0 %), no-call
8.2 % (cap 8.2 %); copies of one answer per train sample 1: 225, 2: 232, 3: 938 (cap 3 holds; with the train original
at most 4, 3 sources 5 via a T9 row equal to its source); 4,052 distinct answers in 6,656 rows (61 %).
Per model: ~15.4 M tokens with 20 % replay, ~18.5 h on one T4 at plan3_final's rate (plan said 31.7 h).
sha256 (16 hex) full: t2a 1aff4d7623135dd7, t2b 99c58cbb0c8fbe4b, t3 b59b22f7538b8348, t4 476db2bc4757f868,
t5 de4e6e93a3a10b11, t6 12f91d9bf38c37a7, t7 0dc6170de2466c82, t8 e16eebd4d28697b9, t9 b175bfb8a546a6cb;
fold 0: t2a 812d2b04aac1664f, t2b c7fea4d13cbbdc94, t3 07b958392b6baaab, t4 3512cdb358a8e2b5, t5 59d8d1eab3db256b,
t6 0cb05bcabd3000bb, t7 f2aa9bf8f935a99b, t8 40788e4a10137e84, t9 8296dda61da5e8d9.
Decision: KEEP, data v4 frozen. Whether the new data raises the score is the fold-0 pilot's question (plan3_final §3).

## 13 Nov 20:30 — Plan 3 pilot prepared (fold 0), waiting for the user's go

Slices (`scripts/p3/make_pilot.py`, from data v4 fold-0 files, Qwen tokens counted as train.py encodes them):
A 1,107 rows / 2.00 M tokens / 346 stream steps (every type at its token share: t2a 346, t2b 73, t3 83, t4 8, t5 29,
t6 230, t7 124, t8 107, t9 107); A' (`A2`) 1,121 rows / 2.01 M / 351 steps, no T7. Plans: `scripts/plans/p3_pilot_A.json`
(acc8), `p3_pilot_A2.json` (acc9), `p3_pilot_B.json` (acc7: replay only, `--max-steps 346`, same lr 1e-4): GPU0 from 0012
m1 (seed 2026), GPU1 from 0012 m2 (seed 2027), holdout splits, then the m1+m2 soup scored on the 386 validation samples
with 0012's settings (avg5_train, budget 60 s, --denoise), sharded on both GPUs. Every flag checked against train.py /
infer.py. Rules: plan3_final.md section 3 (unchanged).
Not pushed: the 0012 m1/m2 adapters are not on this machine (outputs/notes-aux holds only metrics), so the pilot needs
the download from main and the upload of adapters + slices + readings + code to acc7-acc9 (~1.6 GB, plan3_final 7.2),
which waits for the user's go. Week quota on acc7-acc9 resets 14 Nov 07:00 GMT+7.

## 13 Nov 20:48 — Plan 3 pilot on fold 0 RUNNING (user's go 13 Nov ~20:35)

Design: plan3_final.md section 3, unchanged. Data v4 slices (`scripts/p3/make_pilot.py`): A 1,107 rows / 2.00 M tokens,
A' 1,121 rows / 2.01 M (no T7). Each kernel: GPU0 continues 0012 m1 (seed 2026), GPU1 0012 m2 (seed 2027), lr 1e-4,
holdout splits; then the m1+m2 soup scored on the 386 validation samples with 0012's settings (avg5_train, budget 60 s,
--denoise), sharded on the two GPUs.
- A  `vhiminh/lifemate-p3-pilot-a` (acc8, plan `p3_pilot_A.json`; QUEUED at push, re-pushed by retry_push.sh)
- A' `chngque/lifemate-p3-pilot-a2` (acc9, `p3_pilot_A2.json`), RUNNING 20:50
- B  `datne11/lifemate-p3-pilot-b` (acc7, `p3_pilot_B.json`: replay only, --max-steps 346), RUNNING 20:50
Inputs per account: `<owner>/p3pilot-in` (0012 m1/m2 adapters downloaded from main `lifemate-notes-aux`, 2 x 233 MB,
+ the branch's slice), `<owner>/lifemate-readings`, code re-uploaded 20:40 (stream code of 13 Nov).
Decision rules (fixed before, plan3_final section 3, paired on the 386 samples; 0012 = 71.57, random half 76.97,
held-out half 65.63, asks 44):
1. The better of A / A' meets all five: >= 72.57; >= B + 0.5; random half >= 75.97; held-out half (184) >= 64.63;
   asks within 44 +- 10 -> the weekend runs that branch's mix (A' >= A: without T7).
2. Neither A nor A' meets rule 1, but B >= 72.57 -> the gain is from more training, not the new data: weekend = replay +
   T2a only.
3. No branch >= 72.57 -> no weekend run, submit 0019 (public 69.72).

## 14 Nov 00:45 — Plan 3 pilot on fold 0: RESULT, rule 3 -> no weekend run (data v4 DROPPED for this round)

All three kernels COMPLETE (A 00:21, B ~00:25, A' 00:31 GMT+7); every model trained to its last step (A 346/346,
A' 351/351, B 346 steps); eval 386/386 each, none over 30 s. Paired bootstrap (`scripts/compare_runs.py`):

| branch | all | random 202 | held-out apps 184 | asks | vs 0012 (95 %) |
|---|---|---|---|---|---|
| 0012 (base) | 71.57 | 76.97 | 65.63 | 44 | - |
| A (v4 slice, with T7) | 70.37 | 75.28 | 64.98 | 42 (+2 repeat) | -1.19 [-3.72, +1.32] |
| A' (v4 slice, no T7) | 71.31 | 75.18 | 67.06 | 39 (+4 repeat) | -0.26 [-2.93, +2.44] |
| B (replay only, 346 steps) | 72.36 | 73.98 | 70.57 | 47 | +0.79 [-1.75, +3.30] |

A' - B = -1.05 [-3.89, +1.75]; A - B = -1.98 [-4.82, +0.80], held-out half A - B = -5.59 [-10.33, -1.00];
A' - A = +0.94 [-1.38, +3.31].
Rules (fixed 13 Nov 20:48): rule 1 fails (best new-data branch A' 71.31 < 72.57 and < B + 0.5 = 72.86); rule 2 fails
(B 72.36 < 72.57); **rule 3 applies: no weekend 14-model run; 0019 (public 69.72) stays the submission.**
Reading: the data trains mechanically as planned (one pass, no crash, asks in range), but on fold 0 it does not beat
more replay; the only clear signal is that the new data costs B's gain on the six held-out apps. T7 (Gemini
rewordings) is the worst part (A < A'). All differences except A vs B on held-out apps are inside the noise.
Quota used: ~3.4 h on each of acc7/acc8/acc9. Outputs: `outputs/p3-pilot-{a,a2,b}/`.

## 14 Nov 03:30 — T10 trial: Gemini requests for the 11 public-only apps, checked offline (no training, user's call)

Why: the pilot lost points on apps the model had not seen, and the research read on 14 Nov (ToolACE, DIVE,
arXiv 2601.17829, Spiegelhalter 2025) says new, diverse situations generalise, copies do not. T6 covers these apps with
code templates only. The user asked for a trial batch and an offline data check instead of a training pilot (14 Nov).
Design (`scripts/p3/make_t10.py`): 44 batches x 4 requests, 4 per app; app data from `make_synth.py`'s state code, specs
from the public catalog, 3 real non-validation train examples with read-before-write; Gemini via agy writes, a blind
Gemini pass answers, kept only on the same calls + simulator replay + T9's checks.
Rules (fixed before the run), data OK for training when all hold:
1. kept >= 40 % of generated requests; 2. every one of the 11 apps has >= 5 kept rows; 3. distinct tool sequences
>= 50 % of rows, near-duplicate pairs (word Jaccard >= 0.8) <= 5 % of rows; 4. `data_gate.py` passes on t10_full;
5. an Opus review of 40 random kept rows finds <= 2 WRONG (wrong call, wrong value, unnatural or un-Vietnamese request).
Limit (stated before): an offline check shows the data is correct and varied, not that it raises the score; data v4
passed every offline check and still lost the pilot.
Result (14 Nov ~04:30): Gemini wrote 176 requests; 113 kept by judge + simulator (64 %; "no public-only app call" 35,
"judge differs" 26), 103 after build (10 rare regional words), 99 after the gate (4 G2: full catalog names as search
queries). Rules: 1 PASS (64 %); 2 FAIL (grocery 4, parking 5); 3 FAIL (distinct tool sequences 46.6 % < 50 %,
near-duplicates 0 % pass); 4 FAIL (G4 in_vocab 0.963 < 0.97 from brand/model names, digits gap 0.118 > 0.10);
5 FAIL (Opus, 40 rows: 6 WRONG, 21 STYLE, 13 OK; report in the session scratchpad `t10_review_report.md`).
WRONG: stock symbols guessed from made-up company names (10 of 16 symbol calls ungrounded, checked by code: `symbol` has
no x-ref so T9's id check skips it); one origin = full work address where the user named the school.
STYLE: helper word not the city's (giùm 53 % of Hà Nội rows vs 3 % in train), tool descriptions echoed in the request
(8/40), catalog names said with units/model codes (500ml, WH-CH520), the user saying their own profile data, 4 rows
per batch with the same shape. **T10 as built: NOT OK for training.** Fixes are code-side (filters, prompt/page
changes); rerun of the trial needs only agy quota.

### 14 Nov ~05:00 — T10 trial 2 (user's go: "sửa 6 điểm rồi chạy lại mẻ thử")

Fixes in `make_t10.py`, all code-side (no request text written): (1) `symbol` must be said in the request or read in an
earlier result; writer told to say the ticker or read the portfolio; (2) per city: a helper word with its pronoun dropped
so the share of rows with one matches the city's train share, the rest take the city's helper mix
(`review_rules.CITY_HELPERS`), closing particle redrawn from the city's real closings; (3) a request sharing a 3-word
run with its apps' tool descriptions is dropped unless real train requests say that run twice or more (train: 5.4 % of
requests share one); (4) Gemini sees product names without pack size, unit or model code (the simulator's search still
finds them, checked on 8 products); (5) requests saying the user's own name/address, or a place argument equal to the
profile address without "nhà/chỗ làm/công ty", dropped; (6) each request gets a target tool in rotation over the app's
tools, at most 2 rows per batch with one tool sequence. Trial 1 moved to `outputs/p3/t10_trial1/`.
Rules unchanged (the five above), same size (44 batches x 4), new Opus review on 40 fresh rows.
Result trial 2 (14 Nov ~05:40): 129 / 176 kept (73 %; judge differs 19, "?" 15, echoes a description 9), 114 after build
(15 rare regional words), 114 after the gate. Rules: 1 PASS (73 %); 2 PASS (every app >= 8); 3 FAIL narrowly
(distinct tool sequences 48.2 % < 50 %; near-duplicates 0); 4 PASS (in_vocab 0.972, digits gap 0.094); 5 FAIL (Opus,
40 fresh rows: 5 WRONG, 15 STYLE, 20 OK; trial 1: 6 / 21 / 13). Trial-1 problems gone (0 guessed tickers, 0 unit/model
names, 0 own name/street, 0 Hà Nội "giùm" in the sample). New WRONG: "nhà"/"chỗ làm" passed literally as a place
argument (4 rows, confirmed by code: 4 in the whole file; train always passes the full profile address), and a bug of
this build: dropping "giùm mình" then redrawing the closing "với" left a bare verb ("…, tra cứu.", 1 WRONG + 2 STYLE).
STYLE left: profile pronoun mismatch (Bác Tư says "bác", train 3/188), two-word tool echoes ("điểm danh thói quen",
"kết thúc đỗ xe"), "120000" / "29/3" written as digits, "liền" in Hà Nội. **T10 trial 2: NOT OK yet**; all fixes code-side.

### 14 Nov ~06:10 — T10 trial 3 (user's go: "sửa rồi chạy mẻ thử thứ ba")

Fixes after the trial-2 review, code-side: literal "nhà"/"chỗ làm" place arguments mapped to the profile address before
the simulator replay (gen and judge alike; place keys + near/from/to); the helper drop skipped when the helper sits in
the last 3 words and " với" no longer redrawn (the bare-verb bug); pronouns: Gemini is told the profile's usual forms
(>= 10 % of its train requests) and a request with a form the profile uses in < 3 % of train requests is dropped;
bookkeeping words from the descriptions that no train request says (ghi nhận, kết thúc, điểm danh, tra cứu, tạo yêu
cầu, trạng thái, phiên đỗ, chuỗi ngày, đang nắm, tích thói quen) dropped; non-phone 4+ digit numbers and d/d dates
dropped; "liền", "lẹ" checked by city rate (< 5 %); apps with 1-2 tools always get a companion app and every other
request is a two-app task (rule 3's structural cap). New states (prepare seed 103). Rules unchanged; trial 2 moved to
`outputs/p3/t10_trial2/`.
Result trial 3 (14 Nov ~06:50): 122 / 176 kept (69 %), 113 after build, 113 after the gate. Rules: 1 PASS (69 %);
2 PASS (every app >= 8); 3 FAIL (distinct tool sequences 42.5 %, worse than trial 2: Gemini rarely follows the two-app
target, 40 / 113 requests have one call; near-duplicates 0); 4 PASS (in_vocab 0.977, digits gap 0.064); 5 FAIL (Opus,
40 rows: 4 WRONG, 16 STYLE, 20 OK; trials 1-2: 6 and 5 WRONG). Trial-2 problems gone in the sample (no literal "nhà",
no bare verb, no "tra cứu", no own name/address, every ticker said or read). WRONG: `reminders.create` with
`repeat: "once"` nobody asked for (2; code count: 4 of 6 T10 reminders vs 0 of 115 in train: T10 never runs T9's
off-convention filter on shared tools), a place value taken from app data the user did not say (1), SMS content that
invents and drops parts of what the user asked (1). STYLE: "em" about oneself for profiles that never say it (the
pronoun table also counts "em" addressing the assistant), city words outside REGIONAL ("tớ" Đà Nẵng, "nhé/nha" Huế),
app-description echoes ("theo dõi thói quen", "cập nhật lại số lượng"), two closings or a helper said twice.
**T10 trial 3: NOT OK yet.**

### 14 Nov ~07:10 — T10 trial 4 (user's go: "sửa rồi chạy mẻ thử thứ tư")

Fixes after the trial-3 review, code-side: T9's off-convention filter on shared tools (a key train uses in < 20 % of
that tool's calls; calendar.list_events dates exempt); place values must be said (>= 60 % of their words) or read in an
earlier result or be the profile address; message/note contents with > 30 % words neither said nor read dropped;
self-pronouns counted only after giúp/giùm/dùm/hộ/cho/của or opening the request (the table no longer counts "em"
addressing the assistant), Gemini told the profile's usual forms from that table; bookkeeping words banned when said in
<= 2 train requests (adds cập nhật, danh mục, theo dõi thói quen, tích) and app descriptions/names in the echo check;
city-rate check (< 5 %) adds tớ, nhé, nha, ký; rows with two closings or a repeated helper + pronoun dropped; the last
request of every batch (and every other one for 1-2 tool apps) must be a two-app task, dropped if the second app is
missing; writer told: no unasked optional keys, contents as said, places as said, one closing. New states (seed 104).
Dry run of the new filters on trial 3's Gemini output: 122 -> 89 kept, 70 after build. Rules unchanged.
Result trial 4 (14 Nov ~08:00): 108 / 176 kept (61 %), 89 after build (16 rare city words, 3 double closings), 89 after
the gate. Rules: 1 PASS (61 %); 2 PASS at the bar (habit_tracker 5, pantry 5); 3 FAIL (46.1 %; 49 two-app targets
asked, 25 kept, all met); 4 FAIL (in_vocab 0.974 passes, digits gap 0.114 > 0.10); 5 FAIL (Opus: 10 WRONG, 18 STYLE,
12 OK; 9 of the WRONG are one new problem). New WRONG: search queries take the stored item's capitals, not the user's
("Rau muống" for "rau muống"): query is compared exactly by the scorer (no x-match fuzzy on any *.search), code count
13 of 31 non-contact search queries in the file; the gate's G2 is case-blind so it passed them. STYLE: northern words in
other cities ("kiểm tra" in 7 non-Hà Nội rows, train 0 of 754; "xem"/"vào" where the city says "coi"/"vô"), data names
copied with capitals mid-sentence, rare connectors ("tiện thể", "với nghe"), "danh sách đã lưu" echoes, helper word from
the city mix where the profile has its own. Trial-3 problems gone in the sample (no unasked repeat, no literal "nhà",
places and SMS contents grounded). **T10 trial 4: NOT OK.**

## 14 Nov ~08:40 — T10 full generation (user: "dùng phiên bản tốt nhất, dùng gemini gen dữ liệu", no more trials)

The best version = trial 4's generator plus fixes for every measured trial-4 problem: non-contact search queries take
the request's own span and capitals (13 / 31 wrong in trial 4 -> 0 on a re-collect of trial 4's output); data names
lower-cased mid-sentence when real requests always write that word in lower case there; northern words dropped in
other cities when the city says them < 1 % and Hà Nội >= 2 %, and the writer told each city's avoid/prefer words from
train; "tiện thể", "vậy kìa", "danh sách đã lưu", "mục đã lưu" banned; "với" + closing or "với" twice dropped; reads
that find nothing dropped; helper word from the (profile, city) mix. Research table (14 Nov) built in:
asks as When2Call does them (a request missing one required, user-supplied value; writer and judge must both end in
`sys.ask_missing_info` with that tool and parameter; ~12 % of requests targeted, train 14 %), no-call rows as T5 does
them (the single public-only app removed, no other app of its group left; 7 % of the file), one copy per answer,
11 apps the model never trained on. 660 batches x 4 = 2,640 requests (60 batches per app), prepare seed 105.
Acceptance (the same five rules, on the final file): kept >= 40 %; every app >= 5 rows; distinct tool sequences >= 50 %
and near-duplicates <= 5 % (stated now: with 11 apps and ~35 tools the full-file share must fall as rows grow; also
reported on random 113-row slices, the trial size); `data_gate.py` passes; Opus finds <= 2 WRONG in 40 random rows.
Training note (not data): the pilot showed new data must not crowd out the replay of unseen-app synthetic rows; T10 is
meant to be mixed on top of a fixed replay share, not to replace it.
Result of the full run, first build (14 Nov ~10:00): 1,397 / 2,640 kept (53 %), 1,144 rows after build + near-duplicate
drop; gate passes (in_vocab 0.974, digits gap 0.040 after switching to digit shares measured on train's readings; G4
had failed by 0.003 with drills.DIGIT_SHARE); near-duplicates 0; every app >= 66; asks 14.4 %, no call 7.0 %;
distinct tool sequences 8.7 % of the file (41.6 % on 113-row slices): rule 3 fails, as stated before the run.
Opus on 40 random rows: 8 WRONG, 14 STYLE, 18 OK; 6 of 8 asks WRONG: count asks (seats, tickets, cart quantity) that
train never makes (0 of 217 train asks ask a count; a user booking for themselves without a number gets one) and
habit-log date asks ("đã tập yoga rồi" = today). Other: recipe method requests stopped at search (27 of 54), Em Linh
saying "vợ" (0 of 219 train rows), "trừ bớt" in 43 of 72 pantry rows, translator over-represented (91 rows).
Fixes (code): those four asks never targeted and dropped; grocery count asks with a count word dropped; recipe method
without recipes.get dropped; vợ/chồng only for profiles that say them; "trừ bớt" banned; "không đi." ending dropped;
lower-casing extended (>= 2 lower-case train uses or lower-case in the catalog); helper word falls back to the
profile's own mix; translator <= 50 rows (<= 25 opening "Dịch"); asks capped at 14 %. Re-collect: 927 rows, asks 7 %.
Extra Gemini batches for asks on train-like parameters only (160 batches, 2 ask targets each, seed 106).
Second build (14 Nov ~13:30): 1,538 kept, 1,170 rows; gate passes (in_vocab 0.973, digits gap 0.026); near-duplicates
0; every app >= 49 (translator capped at 50); asks 11.1 %, no call 7.0 %; query case mismatches 0 of 435; distinct
tool sequences 8.5 % (40.5 % on 113-row slices): rule 3 fails as stated. Opus on 40 new random rows (seed 19):
4 WRONG, 16 STYLE, 20 OK -> rule 5 FAILS. WRONG: 2 grocery cart count asks (47 of 130 asks in the file), 1 return
asked on a shipping order (the tool is for delivered orders; 5 of 6 return asks in the file), 1 Japanese script in a
request (3 rows). STYLE: 12 of 16 are capitals: the trial-4 word-list lower-casing broke names ("cầu Giấy", "Kim mã",
~54 rows) and missed item capitals mid-sentence ("Lẩu", "Vở", ~84 rows); habit-list wording "dạo này"/"duy trì" in
26/23 of 48 rows; SMS text adding "hôm nọ". All 5 no-call rows OK; earlier fixes held (recipes.get, one ticket,
today's habit date, home address, query case).
Fixes (code): grocery cart quantity never asked; returns only on delivered orders and cancels only on undelivered ones
(calls checked against the order status; return asks only when every order is delivered; prepare sets them
delivered); kana/CJK/Hangul requests dropped; casing by names: runs of 2+ capitalised words in the phone's data,
profile and city are protected and restored, a word next to a capitalised word is never lowered, the first word of a
data item is lowered mid-sentence (codes like "ST25" do not count as capitals); one wording per tool sequence at most
25 % of its rows ("dạo này", "duy trì"); SMS content with a time word or "đang ... rồi" not in the request dropped.
Rebuild: 1,086 rows, asks 7.1 %. Extra Gemini ask batches on the five apps with askable values (130 batches,
3 ask targets each, seed 107, b0820-b0949; measured ask yield 0.30). Then rebuild and a fresh Opus review (same rules).
Final build (14 Nov ~15:00, generation STOPPED here at the user's word): 1,641 kept, 1,241 rows; gate passes (in_vocab
0.975, digits gap 0.034); near-duplicates 0; every app >= 46 (translator 46, train_bus_tickets 56); asks 14.0 % (parking
92, pantry 32, returns 25, stocks 18, top-up 7; no count asks), no call 7.0 %; query case mismatches 0 of 390;
non-latin 0; distinct tool sequences 8.1 % (41.3 % on 113-row slices): rule 3 fails as stated. Rule 5 and the overall
judgement (long training, expected score effect of all plan-3 data) go to one comprehensive Opus review.

## 14 Nov ~16:00 — Final data review (comprehensive Opus): data v4 DROPPED, T10 one run only after fixes
Report: scratchpad `final_data_review.md` (not in repo). Rule 5 on 40 new T10 rows (seed 23): 4 WRONG, 5 STYLE, 31 OK
-> FAILS; 3 of 4 WRONG are one bug: public_transit.next_departures `route` = "Tuyến N" in 44 of 48 T10 calls, while
the catalog example is "32" and T6/synth pass the bare number (checked by Claude: T6 16/16 bare); the fourth asks an
alert direction the quote makes obvious (4 rows). Audit: v4 is 76.5 % copies of train gold tokens (T2a 54 % distinct
requests, T6 4.1 % distinct tool sequences); synthetic hearing noise ~1/3 of real (T10 WER 0.030 vs avg5 0.085);
T10 name pools small (events 14, recipes 17, symbols 10 distinct); "coi" ~50 % of non-Hà Nội T10 rows (train
0.07-0.32); T10 asks 53 % parking (92 asks vs 45 bookings), returns 25 asks / 0 executed; leakage clean in fold-0
files, but t3_full holds 351 holdout texts that load_extras cannot catch (packs have no source). Code finding (checked
by Claude): train.py encode_extra passes rename=None, so --mask-names never applies to --extra rows (pilot A/A' ~80 %
unmasked items vs B ~30 % masked): a plausible, unproven cause of the held-out-app loss.
Verdict: do not train on T2a-T9. T10 only after fixes F1 mask names on extra rows, F2 route "Tuyến N" -> "N",
F3 drop inferable direction asks and "bán hết" quantity ask, cap parking asks ~25, F4 re-noise T10 heard texts to
train's rate; then K1 (fold-0, B-matched, 554 T10 rows, replay 0.6/side 0.15, 346 steps; pass = overall >= 71.36,
held-out half >= 68.57, random half >= 72.98, asks 47 +- 10, repairs <= B + 2) and K2 (four aux-full4 copies + all
fixed T10, one pass ~730 steps, soup, public); submit K2 only if K1 passes and K2 public >= 70.22, else 0019 stays.
Fold 0 cannot see T10's apps: K1 can only show harm. Waiting for the user's decision.

## 14 Nov ~06:40 — Final T10 run: K1 (fold-0 no-harm check) + K2 (all-data, from 0019) PUSHED (user's go ~06:15)
Fixes before the run (comprehensive review F1-F4): F1+F4 in `train.py` (train_stream/encode_extra): extra rows now get
--mask-names (per-row rng) and the run's hearing simulation instead of the file's texts (readings view from the
ReadingsBank in a view run, ConfusionNoise otherwise), exactly as the replayed synth rows; tests 161 pass; all 1,149
T10 rows encode with the real tokenizer (322 masked, 0 too long). F2 in make_t10.py: route "Tuyến N" -> "N" (53/53
bare; the simulator does not filter on route). F3: no set_price_alert direction asks, no quantity ask after "bán
hết/toàn bộ"; asks per tool <= 25 (returns <= 12). F5 not needed: t3 is not used. T10 rebuilt: 1,149 rows, gate passes
(in_vocab 0.974, digits gap 0.027), asks 82 (7.1 %), no call 80. Rule 5 re-review of 40 fixed rows (seed 29) running;
if it finds > 2 WRONG, both kernels are cancelled.
- K1 `datne11/lifemate-p3-k1` (acc7, plan `p3_k1.json`): pilot A's recipe (0012 m1/m2 starts, seeds 2026/2027, lr 1e-4,
  ddp train, replay side 0.15) with `--extra t10_k1.jsonl` (553 random T10 rows, seed 553) and `--replay-share 0.6`
  = 346 steps, B's length; then the m1+m2 soup on the 386 validation samples (avg5_train, budget 60, --denoise).
  Pass only if all five (vs B 72.36, paired, compare_runs.py): overall >= 71.36; held-out half >= 68.57; random half
  >= 72.98; asks 47 +- 10; repairs/unparsable <= B + 2. Fold 0 has none of T10's apps: K1 can only show harm.
- K2 `thangnd11/lifemate-p3-k2` (acc6, plan `p3_k2.json`): continues 0019's two view copies (view-full-r2 v2026/v2027,
  one per GPU) with all 1,149 T10 rows, replay 0.6 / side 0.15, lr 1e-4, view transcripts (~719 steps, ~6.2 h), then
  the two-copy soup on public with 0019's settings (view of six readings, lookup 10, 2 shards). Change from the
  reviewer's K2 (four aux-full4 copies): 0019 is the best public model and keeps the view's +1.
- Submit K2 only if K1 passes all five and K2 public >= 70.22 (0019 + 0.5); otherwise 0019 stays.
Rule 5 re-review (40 fixed rows, seed 29): 1 WRONG, 4 STYLE, 35 OK -> PASSES (<= 2). WRONG t10b0347_3: a note saved
from a departure read leaves out the time read and spells the stop out. STYLE: city lower-cased after "từ" (3 rows:
"Huế", "Vinh" are in the lower-case word list and have no capitalised neighbour), one missing helper verb. Full-file
notes from the reviewer (not fixed, kernels already running): "coi" opens 27 % of rows (train 6.7 %); "công thức X"
requests split 14 search-only / 5 with recipes.get. Kernels continue.

## 14 Nov ~07:00 — Final package: hedge check of 0019's package on Kaggle while K1/K2 run (goal "file nộp cuối cùng")
Why now: the decision rule (K2 only if K1 passes all five and K2 public >= 70.22) most likely keeps 0019, and the
package check takes ~1.5 h; running it now for 0019 costs only acc3 quota (fresh 30 h at 07:00). If K2 wins, the same
plan runs again with K2's adapters.
- 0019's LLM adapters (`thangnd11/lifemate-view-full-r2` v2026/v2027, 243.8 MB each) downloaded and uploaded to acc3 as
  `chmchm1201/lifemate-view19-adapters`; the five speech adapters are in `chmchm1201/lifemate-asr-avg5-full`; code to
  acc3 (161 tests pass). Inference code since 0019's build (fab77e2): only off-by-default additions (negative ask bias,
  vote, edit, beams), so the defaults behave as in 0019's run.
- Kernel `chmchm1201/lifemate-pkg-0019`, plan `scripts/plans/pkg_0019.json`: GPU0 `export_models --llm-adapter
  v2026,v2027 (mean) --asr-view-adapters exp7+m10+b+s2027+s2028` (the view's training order), then `solve` = the
  package path (answer-time readings, `--denoise --lookup 10`, package budgets 27 s / 28.5 s), 2 shards; library pins
  of `docker/requirements.txt` for transformers/peft/accelerate (Kaggle's torch 2.11.0 cu130 kept: same torch version,
  and swapping in cu128 would break the image's torchvision).
- Proof checks, fixed before the run: both shards exit 0; `parameters.json` total <= 6B; per-request seconds max <= 30
  on a T4 (the A30 is faster); 634 rows, unique ids, keys id/tool_calls/state_hash, no malformed call. Agreement with
  0019's leaderboard file is reported, not gated: the package hears at answer time and the view from fresh readings
  equalled the saved one on 87 % of public requests (view-bench4), so some answers must differ. The match gate for
  Docker is the local offline run: its lines must equal this Kaggle run's lines on the same samples.
- 07:30 first log of `pkg-0019` (two shards, both models on one T4 each): export OK, **5.143B parameters in total**
  (limit 6B); 2 of the first ~20 requests failed with CUDA out of memory. Not a package bug: the LLM (8.4 GB fp16)
  plus the speech side (averaged Whisper + adapter-switching copy, ~4.8 GB) fill a 15 GB T4; the scoring A30 has 24 GB.
  So the T4 run cannot be the reference file. Change (inference plumbing only, off by default, 161 tests pass):
  `solve.py --asr-device` puts the speech models on a second GPU (Kaggle check only; the package keeps one device),
  and `timing.jsonl` records each request's peak GPU memory (allocated and reserved, summed over GPUs = what one A30
  would hold). Clean check `chmchm1201/lifemate-pkg-0019b` (plan `pkg_0019b.json`: export, then one `solve` process,
  LLM on cuda:0, speech on cuda:1) RUNNING 07:24. Extra proof check: max reserved peak + 1 GB margin <= 24 GB.
  `pkg-0019` keeps running for timing with both models on one GPU (rows hit by OOM excluded).
- `pkg-0019` COMPLETE ~07:50 (export 5.2 min, solve 44.7 / 44.8 min, all exit 0; `outputs/pkg-0019`, JSON/logs only):
  parameters LLM 4.206B (text only) + speech 0.937B (base + five adapters) = **5.143B** (<= 6B; LLM <= 5B). 48 of 634
  requests hit CUDA OOM (the T4 limit above). The other 586, both models on one T4: mean 8.58 s, p95 13.14, **max
  19.10 s**, 0 over 30 s, 0 hard stops.
  Against 0019's leaderboard file on those 586: identical calls 556 (94.9 %), same final state 572 (97.6 %); the rest
  is the answer-time hearing (fresh readings vs saved ones), as expected.
- **`pkg-0019b` COMPLETE ~08:55 (export 3.6 min, one solve 95.6 min, exit 0; `outputs/pkg-0019b`)**, proof checks:
  0 errors on 634 requests; versions torch 2.11.0 (cu130 on Kaggle), transformers 5.22.1, peft 0.21.2, accelerate
  1.15.0, numpy 2.1.3, soundfile 0.14.0 (= the image's pins except the CUDA build); seconds per request (T4, speech
  on the second GPU) mean 8.94, p95 13.59, **max 18.98, 0 over 30 s, 0 hard stops**; peak GPU memory summed over both
  GPUs (= one A30) median 13.55 GB allocated / 15.97 reserved, **max 16.33 / 17.14 GB** -> 17.14 + 1 <= 24 PASS;
  file: 634 rows in public_test order, unique ids, keys id/tool_calls/state_hash, 0 malformed calls; vs 0019's
  leaderboard file identical calls 604/634, same final state 620/634 (97.8 %). **0019's package passes every check on
  Kaggle.** `outputs/pkg-0019b/e2e/submission.jsonl` is the reference for the local Docker run.

### 14 Nov ~09:25 — 0019 package: models downloaded, Docker image building (before K1/K2 decide)
- `outputs/pkg-0019b/models` (10 GB, 39 files) downloaded; all 37 files of its `sha256.json` match. Installed in
  `models/` as hard links (the 3 Nov rehearsal models moved to `outputs/old-models-rehearsal/`); `package_data/readings/`
  = the six transcript sets 0019 was trained and checked with (`outputs/readings`). `sg docker -c "docker build -f
  docker/Dockerfile -t lifemate:final ."` started. If K2 is chosen later, only `models/llm` changes and the image is
  rebuilt the same way.
- Proof checks for the local run (no GPU here; GPU time and memory were proven on Kaggle above), fixed now: build exit
  0; inside `--network none` the pinned versions load and the models load from `/code/models` only; parameter count
  printed by solve.py = 5.143B; CPU run (`LIFEMATE_CPU_DTYPE=bfloat16`, CPU budgets raised, `--limit`) on the first
  public samples: each line must equal `outputs/pkg-0019b/e2e/submission.jsonl` (tool calls and state hash; a
  mismatch is checked for a bf16-vs-fp16 near-tie before anything else); 2 train samples: valid lines, scored
  against gold. Then `predict.sh`'s own path (default command) once with `--network none` on a one-sample split, to
  prove the default command writes `/result/submission.jsonl`.

## 14 Nov ~09:40 — K1 result: FAILS rules 1 and 2 -> decision: 0019 is the final model
`datne11/lifemate-p3-k1` COMPLETE ~09:30 (m1/m2 346/346 steps each, 553 T10 extra rows, 0 skipped, peak 13.0 GB;
infer 386/386, exit 0; `outputs/p3-k1`). Paired bootstrap (`compare_runs.py`), K1 = `pilot_eval` soup of m1+m2:

| | all | random 202 | held-out apps 184 | asks | repairs |
|---|---|---|---|---|---|
| K1 (T10) | 70.05 | 73.37 | 66.40 | 45 (+1 repeat) | 6 |
| pilot B | 72.36 | 73.98 | 70.57 | 47 | 4 |
| 0012 | 71.57 | 76.97 | 65.63 | 44 | 7 |

K1 - B = -2.31 [-4.82, +0.17] (16 better / 33 worse); held-out apps -4.17 [-8.12, -0.38]; random -0.61. K1 - 0012 =
-1.52 [-4.23, +1.15]. Time mean 9.50 s, max 21.3 s.
Rules fixed before the run: (1) overall >= 71.36: **FAIL** (70.05); (2) held-out half >= 68.57: **FAIL** (66.40);
(3) random half >= 72.98: pass (73.37); (4) asks 47 +- 10: pass (45); (5) repairs/unparsable <= B + 2 = 6: pass (6, 0
unparsable). **K1 fails -> K2 cannot be chosen whatever its public score; 0019 (`thangnd11/lifemate-view-full-r2`
v2026/v2027, public 69.72) is the final model.** The same pattern as pilot A: new generated data costs the held-out
apps what replay alone gains (A - B held-out -5.59, K1 - B -4.17), now with names masked and hearing simulated, so the
cause is the data itself, not F1/F4. Ledger: phase "final package (14 Nov)", `0025_p3-pilot-b` (inconclusive),
`0026_p3-k1-t10` (discard), `0019_view-full2` tagged final-model.
K2 keeps running on acc6 (it cannot change the decision); its public file will still be merged and checked when it
ends, as the goal asks, but an upload of it cannot change anything.
Docker: `lifemate:final` built (exit 0) with 0019's models (see the 09:25 entry). Next: the offline local run.
- 09:45 image check, `docker run --network none lifemate:final`: torch 2.11.0+cu128 (CUDA 12.8), transformers 5.22.1,
  peft 0.21.2, accelerate 1.15.0, numpy 2.1.3, soundfile 0.14.0; `/code/models` = asr_base, asr_view, llm,
  parameters.json (5,142,624,256), sha256.json; a request to huggingface.co fails (URLError): no network.
- First CPU run (bf16, `--memory 13g`) killed by the memory limit while loading the LLM (exit 137: the fp16 -> bf16
  conversion holds a second copy). Retried with `LIFEMATE_CPU_DTYPE=float16` (no conversion, and the same dtype as the
  GPU run), `--memory 13500m --memory-swap 14500m`.
- `docker/README.md` filled in: measured time (Kaggle T4, package path, 634 public samples), parameters per part,
  final training flags, export command, file list; Data section rewritten: notes_v2 written by Gemini 3.8 Flash (side
  task in the final model), synth_samples written by code (with Claude Code as coding assistant), B's synthetic
  speech (VieNeu-TTS), the Gemini-written T10 and T2a-T9 sets tried and dropped (not in the final model), and the
  test-side inputs used in development (public tools catalog, public leaderboard scores for model choice).
- **Offline CPU run vs Kaggle (10:19):** `--network none`, float16 on CPU, `--limit 2`: public_0002 (876 s on CPU)
  and public_0003 (1,357 s): **tool calls and state hash identical to `outputs/pkg-0019b/e2e/submission.jsonl`** for
  both; solve printed 5.143B parameters and the pinned versions; 0 errors. CPU seconds say nothing about the A30.
- **Default command (10:23):** `docker run --rm --network none ... lifemate:final` (no command given, so
  `predict.sh`) on a one-sample copy of public_test mounted as the parent folder: exit 0, wrote
  `/result/submission.jsonl` and `timing.jsonl` (valid line); on CPU the speech step alone took 86 s, so the 27 s
  budget left no LLM step (expected on CPU; on the T4 the whole request takes <= 19 s).
- **Train samples (10:57):** train_0001 (5 calls) and train_0002 (1 call), CPU float16, offline: both score 1.0 against
  gold (state hash equal). Train was seen in training, so this only shows the train-layout path works.
- **Final image and archive (11:17):** rebuilt with the filled-in README (`grep -c FILLED` = 0 inside the image;
  parameters.json 5,142,624,256; LLM weights sha256 `aeafa027…` = `models/sha256.json`); image `f1d1680e5325`
  (13.8 GB content). `docker save lifemate:final | pigz > lifemate_final.tar.gz`: **13,759,149,752 bytes, sha256
  `37c43451262c2d17f0676f3f1f73fd7678d848ec082ef0c28976d2f1a0eb74f8`**, repo root (gitignored). Last check running:
  `pigz -t`, `docker rmi` + `docker load -i lifemate_final.tar.gz`, then public_0002 offline from the loaded image
  against the Kaggle reference line.
- **Reload check (11:44):** `pigz -t` OK; `docker rmi lifemate:final`, `docker load -i lifemate_final.tar.gz` -> image
  `f1d1680e5325` (the same ID); public_0002 from the loaded image, offline: tool calls and state hash equal to the
  Kaggle reference. 

### Final package — summary (14 Nov 11:45)
- Model: **0019** (`thangnd11/lifemate-view-full-r2` v2026/v2027 soup + five-adapter readings view), public 69.72;
  chosen because K1 failed rules 1-2 (entry 09:40).
- **`lifemate_final.tar.gz`** (repo root, 13.76 GB, sha256 `37c43451…74f8`): `docker load -i lifemate_final.tar.gz`
  gives `lifemate:final`; default command `predict.sh`; offline (no network needed or reachable).
- Proven: 5,142,624,256 parameters (LLM 4,205,751,296 < 5B); all 634 public requests through the package path on a T4:
  0 errors, max 18.98 s (<= 30 s), peak memory 17.1 GB (< A30's 24 GB); Docker CPU runs equal the Kaggle package run
  on 3 public samples (before and after save/load) and score 1.0 on 2 train samples; README filled in and Data section
  made honest.
- Public files (`outputs/final/`, gitignored): `submission_public_0019_leaderboard.jsonl` = the file that scored 69.72
  (saved readings); `submission_public_0019_package.jsonl` = what the Docker image itself produces on public (fresh
  readings; same final state on 620/634). Nothing new needs uploading.
- Open: K2 (`thangnd11/lifemate-p3-k2`) still running; its public file is merged and checked when it ends, for the
  record only (it cannot be chosen).

## 14 Nov ~12:20 — K2 finished; public file checked (for the record; it cannot be chosen)
`thangnd11/lifemate-p3-k2` COMPLETE ~12:15: k2026 and k2027 718/718 steps each (1,149 T10 rows, 0 skipped, ~320 min),
public infer both shards exit 0 (30.1 / 30.6 min), mean 5.65 s, max 12.27 s, 2 repairs. Merged in public_test order:
**`outputs/p3-k2/submission_public_k2.jsonl`**: 634 rows, unique ids, keys id/tool_calls/state_hash, 0 malformed calls.
Against 0019's file: identical calls 409/634, same final state 552/634; ends act 515 / ask 84 / empty 35 (0019: 493 /
101 / 40), so K2 asks less. By the rule fixed before the run, K1's failure already decides: 0019 stays whatever K2 scores
on public; an upload of K2 would only be for information. Ledger unchanged (0026 discard covers T10).
**Goal complete: final = 0019, `lifemate_final.tar.gz` built and checked offline (entries 07:00-11:45).**

## 14 Nov ~12:45 — K2 public score: 70.62 (user upload) -> 0019 stays (rule fixed before the run)
- `submission_public_k2.jsonl` scored **70.62** on public (0019: 69.72): +0.90, above the 70.22 bar, but the rule needs
  K1 to pass too, and K1 failed rules 1-2. Decision unchanged: **0019 is the final model**.
- Where K2 changes answers (public, by the apps either file calls): 291 requests use one of the 11 apps train lacks
  (the T10 apps: parking, train_bus_tickets, recipes, event_tickets, ecommerce, public_transit, stocks, grocery,
  pantry, translator, habit_tracker): calls changed on 139, final state on 54; 293 requests on train apps: calls changed
  86, final state 28; 50 no-call requests unchanged. So the public gain most likely comes from the T10 apps.
- Noise: two files differing in final state on 82 requests and in calls on 225: the paired SE of the score difference
  is about 1.0-1.5 points (upper bound 1.5 if every state change flipped right/wrong), so +0.90 is not distinguishable
  from 0. Against it, K1's harm on apps the model never saw (-4.17, CI excludes 0), and pilot B showed replay alone gives
  ~+0.8, so part of K2's gain may be its extra replay steps rather than T10.
- What would change the call: proof that private_test uses the same apps as public_test (then T10's apps are covered
  and K1's unseen-app harm matters less). Nothing in description.md or the data README says which apps private has
  (each split has its own catalog and zaic_tools).
- Ledger `0027_p3-k2-t10` (LB-only 70.62, inconclusive).

## 14 Nov ~13:30 — User: "liều" final round on ALL generated data + ASR with external data (user's go, 14 Nov ~13:20)
The user's call after K2's 70.62: bet that private_test uses public's apps; fit all generated data; time and file-to-file
differences no longer matter, only GPU capacity. Three parallel tracks:
1. **LLM `p3all`**: K2's recipe (continue 0019's view copies, view transcripts, replay 0.6 / side 0.15, lr 1e-4, mask
   names 0.3, notes side task) with **all 7,805 generated rows** (data v4 full T2a-T9 6,656 rows / 10.59 M tokens +
   T10 1,149). Expected ~31 M tokens with replay = ~35.5 h on one T4 (K1/K2 measured 14,600 tokens/min), so each copy
   runs DDP on both T4s (~21 h), two 11 h sessions resumed from `state.pt`. Copies: `vhiminh/lifemate-p3all-a`
   (acc8, from v2026, seed 2026) and `chngque/lifemate-p3all-b` (acc9, from v2027, seed 2027); plans
   `p3all_a202{6,7}_s{1,2}.json`. Then soup of the two on public (0019's settings).
   **Rule fixed now:** the p3all soup replaces K2 only if its public score >= 71.12 (K2 70.62 + 0.5); else K2 ships.
2. **K2 Docker fallback** (acc3): K2's adapters (`outputs/p3-k2/k202{6,7}/adapter`) exported and checked on Kaggle
   exactly as `pkg-0019b`, so a K2 image exists whatever happens to track 1. (Supersedes the 12:45 "0019 stays": the
   user now ships by public score; 0019's image stays on disk as the safe fallback.)
3. **ASR with external Vietnamese speech** (acc2): design and proof rule in its own entry.

### 14 Nov ~13:45 — Track 3: ASR with external speech (FOSD), design and rule fixed before training
- Data: FPT Open Speech Dataset (FOSD; CC BY 4.0; FPT 2018; Hugging Face mirror `doof-ferb/fpt_fosd`, 100 h, 25.9k
  clips, short everyday requests and questions). Allowed by the rules (public data released before 26 Oct 2026, licence
  allows it; used in development only). `lifemate/ext_speech.py` (new) samples 6,000 clips of 1-15 s (seed 2026),
  16 kHz WAV, `synth_manifest_ext.json` with fold 99 (never held out, never evaluated), so `asr_train --synth` mixes
  them like B's synthetic clips (~1:1 with the 5,036 real clips). Risk stated now: FOSD text is lower case, no
  punctuation, numbers in words; only the first letter is capitalised and a full stop added. Prep kernels (CPU, no GPU
  quota): `dangvudinh/lifemate-ext-fosd` (acc2), `chmchm1201/lifemate-ext-fosd` (acc3).
- Training: exp7's recipe (PhoWhisper-medium, LoRA r32, 5 epochs, exp7's folds `--fold-seed 2026`) + the FOSD clips.
  acc2 `asr_ext_a.json`: fold 0 (proof) and the all-data model, seed 2026; acc3 `asr_ext_b.json`: all-data seeds 2027
  and 2028. These replace exp7, s2027, s2028 (view slots 0, 3, 4, the same recipe and seeds) if the rule passes.
- **Rule (B's rule, fixed now):** `asr_compare` of the fold-0 held-out transcripts, ext (e2026 fold 0) against exp7's
  fold-0 OOF (`medium_train.json` on the same clips): keep only if latest-request WER falls with the 95 % interval below
  0, or `critical_ok` rises >= 2 points; and names do not fall by more than 1.5 points (the casing risk). If it fails,
  the ASR track stops. If it passes: a public run of the chosen LLM through `solve.py` (answer-time readings) with the
  new adapters, uploaded by the user; the public score decides.
- p3all-a first log (acc8): view braces in 1,244/5,036 clips; extra rows 7,805 (conv 7,309, tools 496); stream 19,513
  items (extra 7,805, replay main 9,952, side 1,756) = **4,879 steps** on 2 processes; peak 12.56 GB; 0.315 min/step
  (40 steps in 12.6 min) -> **~25.6 h**, so three sessions (11 + 11 + ~4 h) instead of two; expected end ~15:30-16:00
  on 15 Nov, public file ~17:00, still a day before the Docker deadline. Session 3 is pushed when session 2 ends.
- 14:25 FOSD prep done (both accounts, CPU): 6,000 clips, 6.96 h (train audio ~7 h, so ~1:1 as planned). 14:29
  `dangvudinh/lifemate-asr-ext-a` (fold 0 + full, seed 2026) and `chmchm1201/lifemate-asr-ext-b` (full 2027, 2028)
  RUNNING (`--hours 5.5`, deadline 5.2, max-hours 4.5 per model); expected end ~19:00.

## 14 Nov ~14:35 — Goal (user): final model = p3all LLM + FOSD ASR; deliver its public file and its Docker image
User's decision: the final model combines the p3all soup (a2026 + a2027) with the new speech set in view order
e2026 + asr_m10 + b + e2027 + e2028 (FOSD adapters replace exp7, s2027, s2028). The fold-0 ASR rule (13:45 entry) is
now reported only, no longer a gate; the 13:30 rule "p3all >= 71.12 else K2" is replaced by the user judging the
combined model's public file. Fallback: if the combined model cannot be finished by 12:00 on 16 Nov, K2's image
(`pkg-k2-r3`) is built and shipped. Proof checks per step as in the goal text (package run: <= 6B, 0 errors, <= 30 s,
peak + 1 GB <= 24 GB, file format; Docker: CPU lines equal the Kaggle package lines, default command, save/load).
- **K2 fallback package `chmchm1201/lifemate-pkg-k2-r3` COMPLETE ~15:00** (export 3.8 min, solve 93.0 min, exit 0;
  `outputs/pkg-k2-r3`, JSON/logs only): 5,142,624,256 parameters; 634/634, 0 errors; mean 8.69 s, p95 13.43, max
  18.94 s, 0 over 30 s, 0 hard stops; peak reserved 17.14 GB (+1 <= 24 PASS); file `package_public_k2.jsonl` OK
  (634 rows, ids unique, keys, 0 malformed); vs K2's leaderboard file (70.62): identical calls 612/634, same final
  state 627/634. Models stay on Kaggle; downloaded and built only if the fallback is needed.
- **ASR fold-0 result (`dangvudinh/lifemate-asr-ext-a`, COMPLETE ~17:25; fold 0 153 min, full 179 min, exit 0; 6,000
  FOSD clips added to 3,295 / 5,036 real ones):** fold-0 eval WER by epoch 38.86 -> 9.27 (exp7's fold 0 ended at 8.5-8.8).
  `asr_compare medium_train.json (exp7) vs e2026 oof_0.json`, 1,741 fold-0 clips:

  | slice | WER exp7 -> FOSD | change (95 %) | names | numbers | critical_ok |
  |---|---|---|---|---|---|
  | all turns (1,741) | 8.77 -> 9.78 | +1.01 [+0.61, +1.39] | 86.0 -> 85.1 | 96.3 -> 94.0 | 80.1 -> 76.5 |
  | latest requests (515) | 9.06 -> 10.35 | +1.29 [+0.70, +1.88] | 88.4 -> 88.1 | 98.1 -> 94.4 | 76.1 -> 74.7 |
  | earlier turns (1,226) | 8.51 -> 9.25 | +0.74 [+0.24, +1.23] | 84.0 -> 82.5 | 94.4 -> 93.5 | 82.8 -> 77.7 |

  **The 13:45 rule FAILS clearly: hearing is worse** (WER up with the interval above 0, critical_ok -1.4, numbers
  -3.7 on latest requests). Likely cause: FOSD's style (lower case, no punctuation, numbers as words) pulls the
  readings away from train's (digits, capitals), as stated as the risk before the run. Under the goal this result is
  reported only (the user decided to use the new ASR); the recommendation to the user is to keep the old five adapters.
- 17:35: e2026 full adapter collected (`outputs/asr-ext-a/e2026/full/best`) and uploaded to acc3 as
  `chmchm1201/lifemate-asr-e2026` (path `e2026/full/best`) for the final package run; e2027/e2028 come from
  `chmchm1201/lifemate-asr-ext-b` (still RUNNING), asr_m10/b from `chmchm1201/lifemate-asr-avg5-full`.
- 17:36: `chmchm1201/lifemate-asr-ext-b` COMPLETE (e2027 170.5 min, e2028 183.1 min, both exit 0); both
  `full/best` adapters are in its output, attached to the package run with `--from-kernel`. Speech side of the final
  model ready: e2026 + asr_m10 + b + e2027 + e2028 all on acc3.
- **17:40, user decision after the fold-0 result: keep the OLD speech model** (0019's five view adapters asr_medium +
  asr_m10 + b + s2027 + s2028). `scripts/plans/pkg_final.json` now uses that speech spec (same as pkg_0019b / pkg_k2);
  the final model = p3all soup (a2026 + a2027) + 0019 speech. The FOSD adapters (e2026/e2027/e2028) are DROPPED.
  Docker: `models/asr_base` and `models/asr_view` stay 0019's (already in the image), only `models/llm` changes.
- 18:15: session 3 now also pushed automatically: `scratchpad/chain3.sh` (background) waits for each session-2 chain
  to print "S2 DONE <slug>", then pushes `p3all-a3` (acc8) / `p3all-b3` (acc9) with the s2 plan, `--from-kernel` the
  session-2 slug, skipped if `metrics.json` already says finished. Quota check 18:06: acc8 5.23 h / acc9 5.19 h used of
  30 h (reset 21 Nov 07:00); planned use 11.6 + 11.6 + ~4 = ~27 h, about 3 h spare per account.
- **15 Nov ~00:35, p3all session 1 done** (both `ddp` exit 0, 665 min): a2026 2,123 / 4,879 steps (items 8,492 /
  19,513), a2027 2,108 / 4,879 (8,432); `finished` false as planned. `skipped` 1 (a2026) and 4 (a2027) = items longer
  than `--max-seq-len` (encode returns None, train.py:237), not lost steps and not OOM (no `skipped_tokens` lines);
  same rule as K1/K2. Session 2 RUNNING after queue retries: `vhiminh/lifemate-p3all-a2-r3` (acc8) and
  `chngque/lifemate-p3all-b2-r2` (acc9), `--resume` from session 1; expected end ~12:30; session 3 then auto-pushed
  (`p3all-a3` / `p3all-b3`), expected end ~16:30.
- **15 Nov ~11:30, p3all session 2 done** (ddp exit 0, ~663 min each). Resume proof from the logs: a2026 "resumed ...
  step 2123 of 4879, item 8492" -> 4,309 steps (item 17,236 / 19,513); a2027 "resumed ... step 2108 of 4879, item 8432"
  -> 4,279 (17,116). `skipped` (cumulative, over-length rows) 7 and 10; 0 `skipped_tokens` (no OOM). Session 3 pushed
  automatically: `vhiminh/lifemate-p3all-a3` RUNNING (570 steps left, ~3 h); `p3all-b3` (acc9, 600 left) being pushed.
- 11:45: `chngque/lifemate-p3all-b3` RUNNING too. Quota left acc8 7.74 h / acc9 7.82 h (session 3 needs ~3.5 h).
  Step 3 automated (`scratchpad/final.sh`, background): when both session-3 chains end, check `finished` and
  steps == 4,879 (stop otherwise), collect both `adapter/` folders, upload to acc3 as `chmchm1201/lifemate-p3all-adapters`,
  push `pkg-final` (pkg_final.json, same options as pkg-k2-r3: `--hours 3.0`, pinned pip, `lifemate-asr-avg5-full`),
  wait and collect. Proof checks after it ends (same as pkg-k2-r3): <= 6B parameters, 0 errors, max <= 30 s,
  peak + 1 GB <= 24 GB, 634 rows in id order, unique ids, keys, no malformed call; compare with 0019 and K2 files.
- **15 Nov ~14:35, a2026 (copy A) DONE** (`vhiminh/lifemate-p3all-a3`, ddp exit 0, 183.9 min): resumed at step 4309 /
  item 17236; `finished` true, **4,879 / 4,879 steps, 19,513 / 19,513 items**, 17.78 M tokens; skipped 8 over-length
  rows in all three sessions (0 OOM). Waiting for a2027 (`p3all-b3`).
- **15 Nov ~14:50, a2027 (copy B) DONE** (`chngque/lifemate-p3all-b3`, ddp exit 0, 194.0 min): resumed at step 4279 /
  item 17116; `finished` true, **4,879 / 4,879 steps, 19,513 / 19,513 items**, 17.85 M tokens; skipped 11 over-length
  rows in all (0 OOM). Step 2 proof passed for both copies; final.sh now collects the adapters and pushes `pkg-final`.
- 15:00: adapters uploaded to acc3 (`chmchm1201/lifemate-p3all-adapters`: a2026/adapter, a2027/adapter, 244 MB each);
  `chmchm1201/lifemate-pkg-final` RUNNING (inputs lifemate-data, lifemate-code, lifemate-asr-avg5-full,
  lifemate-p3all-adapters); expected end ~17:00.
- **15 Nov ~16:55, `chmchm1201/lifemate-pkg-final` COMPLETE** (export 4.0 min, solve 97.9 min, both exit 0;
  `outputs/pkg-final`, JSON/logs only). Final model = p3all soup (a2026 + a2027) + 0019 speech. Proof checks, all PASS:
  5,142,624,256 parameters (LLM 4,205,751,296 + ASR 936,872,960) <= 6B; 634/634 requests, 0 errors, 0 hard stops;
  mean 9.13 s, p95 14.27 s, max 20.18 s (<= 30 s; none over the 27 s budget); peak 17.14 GB reserved / 16.33 GB
  allocated (+1 GB = 18.1 <= 24); file 634 rows in public_test.jsonl order, 0 duplicates, keys id/tool_calls/state_hash,
  0 malformed calls. Ends: act 506, ask 91, empty 37 (0019 package 494/100/40, K2 514/85/35). Same final state as
  0019's package file 525/634, as K2's 528/634 (identical calls 370 / 366). File for the user's upload:
  `outputs/final/submission_public_p3all.jsonl` (sha256 8fcc4bb8...). Next: Docker (models/llm replaced; speech unchanged).
- **Public score of `submission_public_p3all.jsonl` (user upload, 15 Nov evening): 73.98** = NEW BEST (+3.36 vs K2
  70.62, +4.26 vs 0019 69.72; beyond the ~1-1.5 paired public noise). The p3all soup + 0019 speech is the model
  shipped in Docker (the 13:30 rule ">= 71.12" also passes).
- `docker/README.md` updated for the final model: measured time/memory of `pkg-final` (mean 9.13 s, p95 14.27, max
  20.18, 17.14 GB), LLM row (copies continued on all generated data), new Training step 2b (p3all plans, flags,
  kernels, 4,879 steps, skipped over-length items), export command (`pkg_final.json`), Data: T2a-T10 now IN the model
  (which are code-written and which Gemini-written), the public score 73.98 as the reason; FOSD adapters listed as
  tried and dropped (CC BY 4.0). Final LLM download (`models/llm` of pkg-final, ~8 GB) running, sha256 check after.
- **Docker for the final model (15 Nov ~17:30):** final LLM downloaded, sha256 of all 6 LLM files = `pkg-final`'s
  `models/sha256.json`. `models/llm`, `sha256.json`, `parameters.json` replaced by hard links to `outputs/pkg-final/models`
  (0019's copies stay in `outputs/pkg-0019b/models`); speech files unchanged (31 entries equal to 0019's). All 37 files in
  `models/` re-hashed: ALL OK (LLM weights `b9d83b74...`, was `aeafa027...`). `package_data/` unchanged (the speech
  readings are 0019's). Old archive renamed `lifemate_final_0019.tar.gz`, old image tagged `lifemate:final0019`;
  `.gitignore` now `lifemate_final*.tar.gz`. Build of `lifemate:final` running.
- Build (exit 0): image `lifemate:final` = `87a11145387e`. Inside, offline: README has no FILLED marks and the 73.98
  line; parameters.json 5,142,624,256; LLM weights sha256 `b9d83b74ce80...` = sha256.json; torch 2.11.0+cu128,
  transformers 5.22.1, peft 0.21.2, accelerate 1.15.0 (= Kaggle pins); a request to huggingface.co fails (no network).
  Running: offline CPU float16 run of the first 2 public samples against `outputs/pkg-final/e2e/submission.jsonl`.
- **Offline CPU run vs Kaggle (18:45):** `--network none`, float16, `--limit 2`: public_0002 (905 s on CPU, 2 steps) and
  public_0003 (1,321 s, 5 steps): **tool calls and state hash identical to `outputs/pkg-final/e2e/submission.jsonl`**
  for both; 0 errors; solve printed 5.143B parameters. Next: 1 train sample, then the default command.
- **Train sample (19:05):** train_0001, CPU float16, offline: 5 calls, state hash = gold, **score 1.0** (train was seen in
  training; this only shows the train-layout path works).
- **Default command (19:10):** `docker run --rm --network none ... lifemate:final` (no command, so `predict.sh`) on a
  one-sample public copy: exit 0, `/result/submission.jsonl` + `timing.jsonl` written (valid line); on CPU the speech step
  took 88 s, so the 27 s budget left no LLM step (expected on CPU, same as 0019's check; on the T4 the max is 20.2 s).
  Next: `docker save | pigz`, `pigz -t`, checksums, `docker rmi` + `docker load`, one sample from the loaded image.
- **Final archive (19:16):** `docker save lifemate:final | pigz > lifemate_final.tar.gz` (both exit 0):
  **13,762,538,299 bytes; SHA256 `6424f3af4645a4263e4d2c57adf489f12f36ce4493b0d7e49e5c7542dd75afc5`; MD5
  `c260fb0821a42e52462c9fc7e5c9cf6a`**, repo root (gitignored). `pigz -t` OK; `docker rmi lifemate:final`, then
  `docker load -i lifemate_final.tar.gz` -> image `87a11145387e` (the same ID as the build). Running: public_0002 from
  the loaded image, offline, against the Kaggle line.
- **Reload check (19:57):** public_0002 from the loaded image, offline, CPU float16 (932 s): tool calls and state hash
  equal to the Kaggle line (`outputs/pkg-final/e2e/submission.jsonl`).

### Final package — summary (15 Nov ~20:00)
- **Shipped model:** LLM = p3all soup (0019's two view copies, each continued 4,879 steps on all 7,805 generated rows
  + replay; mean of the two LoRA deltas merged) + 0019's speech (PhoWhisper-medium + exp7, medium10, B, s2027, s2028
  readings view). Public **73.98** (best; K2 70.62, 0019 69.72). 5,142,624,256 parameters; Kaggle T4 check mean 9.13 s,
  max 20.18 s, 0 errors, 17.14 GB peak.
- **Files:** public file `outputs/final/submission_public_p3all.jsonl`; Docker archive `lifemate_final.tar.gz`
  (13,762,538,299 bytes, SHA256 `6424f3af4645a4263e4d2c57adf489f12f36ce4493b0d7e49e5c7542dd75afc5`, MD5
  `c260fb0821a42e52462c9fc7e5c9cf6a`, image `87a11145387e`); fallbacks kept: `lifemate_final_0019.tar.gz`
  (image `lifemate:final0019`), K2 package on Kaggle (`chmchm1201/lifemate-pkg-k2-r3`).
- Not shipped: FOSD speech adapters (fold-0 hearing worse; user kept the old speech model).
- Left for the user: upload the archive to Google Drive and submit the portal form (link + checksum) by 16 Nov 23:59.
- **15 Nov 21:06, portal Test Solution submitted** (user's request, through Claude in Chrome): archive uploaded by the
  user to Drive of tranbadat26072004 (`/drive/u/1`; Drive shows 12.82 GB = 13,762,538,299 bytes), sharing set to
  "Anyone with the link - Viewer"; a logged-out fetch of the link returns `lifemate_final.tar.gz` (13G).
  Link `https://drive.google.com/file/d/1me4lfGd-XN7DXu0umZ4LGFrddQXcwIBs/view?usp=sharing`, MD5
  `c260fb0821a42e52462c9fc7e5c9cf6a` (field checked = local md5sum). Portal: "Testing your solution... can take a few
  hours, up to 24 hours" (1 test per day, reference only). The real submission waits for this result and the user's OK.
