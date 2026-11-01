# LifeMate work log

The latest entry is at the bottom of each section.

## Rules I follow

- All training and inference run on Kaggle (GPU/CPU). This machine only edits code, downloads results and submits.
- Every submission file is downloaded here before it goes to the portal.
- Branches may be created freely, but they merge only into `dev`.
- From the competition rules: the agent never reads `<split>_environment/`, there is exactly one `ToolEnv` per sample,
  every call made is in the submission, and nobody labels `public_test` to train or tune anything.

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
