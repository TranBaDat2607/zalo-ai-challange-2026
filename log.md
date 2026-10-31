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
