# LifeMate: the plan to the Docker submission (Thu 12 Nov 14:00 → Mon 16 Nov 23:59)

Written Thu 12 Nov 2026, about 15:00. All times GMT+7. Plan only: nothing was launched, uploaded or built.

- It replaces the time-unlimited `improve_plan.md` for the last four days.
- **Measured** numbers come from `log.md` and saved runs. **Estimates** are mine and are marked.
- Fixed points: every experiment stops **Mon 16 Nov 16:00**; the image, its checksum and a public Drive link are
  submitted by **Mon 16 Nov 23:59** (two submissions at most, the last one counts).

---

## 1. What is reachable (estimates)

| | Today | After this plan, middle | Range |
|---|---|---|---|
| Validation, fold 0 (386 samples) | 71.57 (0012) | about 72.5 | 71 to 74 |
| Public | 69.72 best (68.71 for the recipe validation prefers) | **about 70.5** | 68.5 to 73 |
| Private | unknown | **about 69** | 65 to 73 |

| Outcome | My probability |
|---|---|
| Private 80 or more | under 1 % |
| Private 75 or more | about 4 % |
| Private 72 or more | about 20 % |
| Private below 66 | about 20 % |

**Plainly: 75-80 on private is unlikely with four days left. The realistic target is 68-71 private, with a checked
image that cannot time out or fail offline.**

Why not more:

- 75 needs about +5 over today. Perfect hearing alone would give about +8 (measured: 79.06-79.78 with perfect text),
  but every cheap hearing idea has failed its check (beams 36.7 % against 50 %, context hints, synthetic voices,
  weight edits, the larger model). The readings view, the best one, was not confirmed on validation
  (69.43 against 71.57 on fold 0).
- The agent side has 7.4 flip-prone and 12.8 never-solved points. Voting gained +0.00; preference training lost
  points twice. What is left are small, low-risk additions.
- Public has sat at 68.7-69.7 for three different recipes. One public score carries about ±2.5 of luck (estimate),
  so the final file can show anything from 68 to 73.
- Private may bring apps that are in no catalogue we have. The package's template conversations cover only the 11
  public-only apps. The unseen-apps half of validation (65.6 on fold 0) is the better guide for such requests.
  Tonight's four-fold baseline gives that number on 633 samples; this section is updated in `log.md` when it lands.

Where the middle estimate comes from (public): baseline 69-69.7; drills +0.3 to +1.0 with about 50 % chance of a
KEEP; notes for the 386 samples 0 to +0.7 with about 40 %; eight copies instead of four +0.2 to +0.5; the speech
long shot +0.5 to +1.5 with about 20 %. Expected sum: about +1.

---

## 2. The shape of the plan

Three tracks run side by side. Only Track A is on the critical path.

| Track | What | Depends on a new idea working? |
|---|---|---|
| **A. Safe image** | Image **F0** from models that exist today (aux-full4: 0012's recipe, four all-data copies, plain five-copy speech; public 68.71, validation twin 71.57). Built and uploaded to Drive by Sat. | No |
| **B. Agent side tasks** | Drills (D, running), Gemini notes for the 386 validation samples (N), both (DN), more copies. Fold tests and all-data copies train **in the same wave**; the fold result picks which copies ship. | Each is judged by its rule |
| **C. Speech long shot** | One speech model first trained on open Vietnamese speech with a permissive licence (VSV-1100, Apache-2.0; LSVSC's Southern and Central part if its CC BY 4.0 is confirmed at the source), then our usual five-copy recipe on top. Four gates; closed at the first failure. Own account (acc9). | Yes; about 20 % |

The final image **F1** is the best candidate of Track B (plus Track C's speech model if it passes). If F1 fails any
check, F0 is submitted.

**Base recipe: 0012's (aux, plain transcript), not the readings view.** The rule fixed on 11 Nov was applied on
12 Nov 01:21: view 69.43 < 70.57, random half −4.82 [−9.01, −0.86]. The public +1.01 is inside public noise and
public is a veto only. One free second look comes tonight (step 0b below).

Quota is counted as session hours, as the earlier runs were charged (one fold pair on 2 × T4 = about 11 h).
Each account can run two full sessions (2 × 11.6 h = 23.2 h) per week and keeps 6.8 h for short jobs.

---

## 3. Experiments and their rules (fixed now, before any result)

Noise of a paired comparison (95 %): fold 0 alone about ±3.3 (measured); three folds about ±1.9; four folds about
±1.7 (estimates; pair against pair was never measured, check C2 measures it).

Shared rule: **no second tries.** A step dropped by its rule is not re-run with small changes.

### 0a. Four-fold baseline (running, free)

- Folds 1-3 of 0012's recipe on acc7/acc8/acc9, results about 20:30-21:30 tonight; fold 0 = 0012.
- Proof: `scripts/compare_cv.py` prints the four-fold mean, the unseen-apps part (633 samples) and each fold.
- Use: the baseline every candidate is paired against, and the private estimate in section 1.

### 0b. View against aux on folds 0 and 1 (free, tonight)

- `outputs/cv1-view` (71.63) against `outputs/cv1-aux` on the same 387 samples, pooled with fold 0 (773 samples,
  about ±2.3).
- Rule: pooled view − aux **≥ 0.0** → the view is reopened: folds 2-3 of the view recipe and two more all-data view
  copies run on Saturday (they take acc8's two slots and one acc6 slot, see section 5), and the view ships only if
  the four-fold gain is ≥ +1.0 with the unseen-apps part ≥ −1.0. Pooled **< 0** → the view is closed for the final;
  the package uses the plain five-copy transcript.
- My expectation: closed (fold 0 is −2.13).

### D. Time and number drills (running on fold 0)

| | |
|---|---|
| Changes | 600 drill packs as a second side task (`train --drills`), answer-time prompt unchanged |
| Pool | wrong number or date in a write, 2.85 points, same with perfect text |
| Expected (estimate) | validation +0.7 to +1.8, public +0.3 to +1.0 |
| Fold-0 screen | `datne11/lifemate-drills-fold0`, result about Fri 00:30; rule already in `log.md` (number/date first errors 16 → ≤ 10 or `minutes` right ≥ 22; mean ≥ 0012 − 0.5; halves ≥ −1.0; repairs ≤ 9; asks ≤ 54) |
| Fold test | folds 1, 2 **pushed Thu 16:19** (`vhiminh/lifemate-drills-cv1`, `chngque/lifemate-drills-cv2`, error-weighted mix from 0012 without the target fold; results ~04:00 Fri), fold 3 Saturday (acc7). Per-fold drills from `make_drills.py --holdout cv:K`, each through the data gate D1-D8 first |
| Mix by error (folds 1-3, all-data) | Fold 0 keeps its fixed family shares (the screen). From fold 1 on, the drill types follow the model's own mistakes: `scripts/drills/error_mix.py` counts wrong values per type (date+time, date, HH:MM, minutes, money, other numbers, ids) in the out-of-fold runs of the **other** folds (fold 1 from folds 0, 2, 3; fold 2 from 0, 1, 3; all-data from all four), never in the fold being tested; weights ∝ wrong values, floor 5 % per type so no type is forgotten; `make_drills.py --mix` then builds 2,500 drills (was 3,000: money and ids, already 97-100 % right, shrink to the floor, so training is shorter) and the same gate D1-D8 must pass unchanged. Generator fixes made for this: digits before a unit now follow their share exactly (error diffusion, so a small type still matches the speech model's style), bare "chủ nhật" left out of weekday drills (train gold reads it both ways, train_0701), more helper-word frames, half-million amounts. Trial mix (from 0012 only) passed the gate on folds 0, 1, 2 |
| Mix rule | The mix is part of D on folds 1-3, so the four-fold rule below judges D-with-mix; fold 0 (fixed mix) stays the screen. If fold 0 keeps D but folds 1-2 lose, the fixed mix is used for the all-data copies |
| Four-fold rule | KEEP if number/date first errors fall by ≥ 25 % pooled, **and** the pooled mean is ≥ baseline − 0.5, **and** the unseen-apps part is ≥ −1.0, **and** repairs and asks stay inside the fold-0 caps scaled by sample count |
| All-data copies | four copies on acc2 Saturday, four more on acc8, in the same wave as fold 3 |
| Cost | 2 fold sessions tonight (23 h, expiring), 1 fold + 4 all-data sessions Saturday (58 h) |
| KEEP / DROP | KEEP → D copies are a final candidate. DROP at fold 0 → tonight's two fold runs are stopped at 00:30 and Saturday's D slots train more copies of the baseline recipe instead |

Known limit: an all-data copy with drills needs about 12.3-13 h for two epochs against the 11.2 h cap, so it ends
near 1.75-1.85 epochs (the baseline copies ended at 1.8-1.97). The learning rate still reaches zero at the cap. The
fold test trains the full two epochs; this gap is accepted and stated in the package README.

### N. Gemini notes for the 386 validation samples

| | |
|---|---|
| Changes | the notes side task covers 68 % of the real conversations in an all-data copy (1,055 of 1,545) because the 386 validation samples never got notes; N adds them (about 2.2 USD of Gemini; **Gemini writes, Claude never writes or edits a note**; readers may only drop notes, as on 8 Nov) |
| Pool | the side task is the largest measured gain (+4.85 on fold 0 at 91 % coverage); all-data copies and folds 1-3 run at 62-68 % |
| Expected (estimate) | validation 0 to +1.0 on folds 1-3, public 0 to +0.7 |
| Test | folds 1-3 with the new notes (coverage about 62 % → 90 %) against tonight's fold 1-3 baselines, paired on 1,159 samples (about ±1.9). Fold 0 cannot test it |
| Rule | KEEP if the pooled gain is ≥ **+0.5**, the unseen-apps part is ≥ −1.0 and no fold is below −1.5. This rule cannot prove a +0.5 gain; it keeps a harmless addition and blocks a harmful one (a true −1.0 passes about 1 time in 15, estimate) |
| All-data copies | four copies on main Saturday, in the same wave as the fold test |
| Cost | 3 fold sessions + 2 all-data sessions (58 h) |
| Needs | the user's Gemini top-up by **Fri 10:00**; notes written, checked by `check_notes_v2.py` and read through by **Sat 06:00**. Missed → N and DN are dropped, their slots follow the table in section 5 |

### DN. Drills and new notes together

- Trained only because the copies must exist before the verdicts: four all-data copies on acc3 Saturday.
- Test: folds 1-3 (acc4-acc6 second slots, Sat 19:30 → Sun 07:30), paired against the baseline folds.
- Rule: DN ships only if D passed, N passed, and DN's own pooled gain on folds 1-3 is ≥ the larger of D's and N's
  minus 0.5. Otherwise the better single one ships.

### C2. Does a larger soup still help? (and the first pair-against-pair noise number)

- Two more fold-0 copies of 0012's recipe (seeds 2028, 2029) on acc7's second slot Saturday; then the four-copy
  soup, the new pair and 0012's pair on the 386 samples. Needs 0012's two adapters on acc7 (466 MB upload, by
  Sat 17:00).
- Expected (estimate): four against two copies 0 to +1.0 on validation; public +0.2 to +0.5 for eight against four.
- Rule: the final uses **eight** copies if soup-4 ≥ soup-2 − 0.5 on fold 0; otherwise four. The new pair against
  0012's pair is reported as the pair noise and is not a decision.

### H. Speech long shot (Track C, acc9 only)

| | |
|---|---|
| Changes | PhoWhisper-medium first adapted on about 150 h of open Vietnamese speech (corpora below), merged, then today's fold recipe and five copies on top. Same size, same speed, same package path. No competition audio in the first stage, so the out-of-fold transcripts stay clean |
| Corpora (checked 12 Nov, sources below) | **1. VSV-1100** (`NhutP/VSV-1100`, MMLab-UIT, 2024): about 1,100 h of spontaneous speech "from a variety of social resources", North/Central/South accents, licence **Apache-2.0** stated by its authors; 131 GB, gated (accept the terms with a Hugging Face account), no accent column, transcript method not stated. Use: a random 100-120 h slice (about 12-14 GB of its shards). **2. LSVSC** (Electronics 13(5), 2024): about 100 h, a dialect label per clip, so its Central and Southern clips (about 30-50 h, estimate) can be taken; **CC BY 4.0 only on the unofficial mirror** `doof-ferb/LSVSC` (11.6 GB): used only if the official page (MDPI article or the authors' Drive) confirms it. Both were released in 2024, before 26 Oct 2026. Neither is likely in PhoWhisper's 844 h (released around the same time, estimate) |
| Rejected corpora | Bud500 (CC BY-NC-SA 4.0, research only on its card; the Apache-2.0 notes cover its code), ViMD (CC BY-NC-ND 4.0), VIVOS, viVoice, Dolly-Audio, VieNeu-TTS dialects (all non-commercial). Non-commercial or no-derivatives licences are a disqualification risk in a prize competition whose winners' code and data are reviewed |
| Pool | hearing: 8.2-9.6 points on validation, more on public; Southern speech 10.2 % word errors against 6.2 % Northern |
| Expected (estimate) | if all gates pass: validation +0.5 to +1.5. Chance that all pass: about 20 % (PhoWhisper has already seen 844 h) |
| Gate H0, Fri 10:00 | for each corpus used: licence permits commercial use and derivatives (Apache-2.0, CC BY, CC0) and the files were published before 26 Oct 2026 (dataset card + first commit date on Hugging Face, quoted in `log.md`); LSVSC enters only with the official source's licence quoted; a listen-and-read check of 50 random VSV-1100 clips against their transcripts (word errors ≤ 10 % by our current speech model's reading, plus spot listening) so bad automatic captions are caught; the slice downloads inside a Kaggle session on acc9 (internet on; the user's Hugging Face token for the gated set, kept out of the repo); loader + smoke test pass; train audio uploaded to acc9 by Fri 18:00. VSV-1100 failing → Track C closed (LSVSC alone, 30-50 h, is too small to move an 844 h model, estimate) |
| Gate H1, Fri about 19:00 | the stage-1 model, before any competition training, reads the latest requests of all 1,545 train samples with at least **1.0 point** fewer word errors than plain PhoWhisper-medium, and Southern is not worse |
| Gate H2, Sat about 19:30 | five-copy model on the new base, out of fold, against `avg5_train.json` (`asr_compare`): latest-request word errors down with the whole 95 % range below 0, **and** requests with every key term right up by ≥ 2 points |
| Gate H3, Sat about 23:00 | the four existing fold agent pairs answer their folds with the new transcripts: pooled gain ≥ 0.0, lower end > −1.0, unseen-apps part ≥ −1.0 |
| Cost | 8 h Friday (expiring hours), 21 h Saturday, about 3 h of scoring |
| KEEP / DROP | all four pass → the package's speech model is replaced. Any failure → speech stays as it is; nothing else is touched |

---

## 4. Wall-clock schedule

| Wave | When | GPU work | Local work (CPU, uploads) |
|---|---|---|---|
| W0 | Thu 15:00 → 21:30 | running: folds 1-3, drills fold 0 | per-fold drills + gate; uploads (order in section 6); H0: release dates from the Hugging Face commit history, LSVSC's official licence, corpus loader |
| W1 | Thu 21:45 → Fri 09:45 | D fold 1 (acc8), D fold 2 (acc9) | 0a + 0b tonight; drills fold-0 verdict Fri 00:30 |
| W2 | Fri 08:00 → 20:00 | F0 export + full public run, twice (acc2, 3 h); H stage 1 (acc9, 10:15 → 18:30) | F0 download, build, checks, Drive upload (user's go); Gemini notes for N; plans and code for Saturday uploaded to all accounts by Fri 22:00 |
| — | Fri 20:00 → Sat 07:00 | none: no account has a full session left before the reset | Drive upload of F0 continues |
| W3 | Sat 07:05 → 19:00 | 15 sessions on 9 accounts (section 5) | watchers; retry while QUEUED; H2 at 19:30 |
| W4 | Sat 19:30 → Sun 07:30 | DN folds 1-3 (acc4-acc6); H3 scoring; public run of the leading candidate | move acc8's four adapters to the assembly account (932 MB) |
| W5 | Sun 08:00 → 20:00 | selection at 08:00; F1 export + full public run, twice (3 h) | public file to the user (veto); F1 download and build (user's go) |
| W6 | Sun 20:00 → Mon 08:00 | reserve: one re-run of a failed job | F1 Drive upload overnight |
| W7 | Mon 08:00 → 16:00 | reserve; speech swap if H passed late; **all experiments stop 16:00** | F1 checks |
| Docker | Mon 16:00 → 23:59 | only the package run if the image changes | section 7 |

The model that ships is chosen **Sunday 08:00**, not Monday. Monday holds reserve and the last checks, because the
slowest steps are the two large transfers (section 7), not the GPU.

---

## 5. Accounts and quota

### Before the reset (hours that expire Sat 07:00)

| Account | Left after the running jobs (estimate) | Use | Left |
|---|---|---|---|
| acc7 | 9.4 | none (too short for a fold); reserve for a Friday re-run of a short job | 9.4 |
| acc8 | 20.4 | W1: D fold 1, 11.6 h | 8.8 |
| acc9 | 20.2 | W1: D fold 2, 11.6 h; W2: H stage 1, 8 h | 0.6 |
| acc2 | 6.1 | W2: F0 export + two full public runs, 3 h | 3.1 |
| acc6, acc5, acc3, acc4, main | 7.1, 5.0, 2.0, 1.9, 0.5 | none | — |

If drills fail on fold 0 (Fri 00:30), both W1 runs are stopped; acc9 then has the full 12 h for H stage 1.

### After the reset (30 h each, 270 h in all)

Case 1: drills kept on folds 0-2, notes ready.

| Account | W3 slot 1 (Sat 07:05 → 19:00) | W3 slot 2 | W4 and later | Hours used |
|---|---|---|---|---|
| acc2 (assembly) | D all-data, seeds 2026/2027 | D all-data, seeds 2028/2029 | F1 export + two public runs (3 h) | 26.2 |
| acc3 | DN all-data ×2 | DN all-data ×2 | export + runs if DN wins (3 h) | 23.2-26.2 |
| main | N all-data ×2 | N all-data ×2 | H3 fold 0 (0.6 h); export + runs if N wins | 23.8-26.8 |
| acc4 | N fold 1 | kept free in W3 | W4: DN fold 1 | 23.2 |
| acc5 | N fold 2 | kept free in W3 | W4: DN fold 2 | 23.2 |
| acc6 | N fold 3 | kept free in W3 | W4: DN fold 3 | 23.2 |
| acc7 | D fold 3 | C2: two more fold-0 copies + soup-4 scoring | H3 fold 1 (0.6 h) | 23.8 |
| acc8 | D all-data, seeds 2030/2031 | D all-data, seeds 2032/2033 | H3 fold 2 (0.6 h) | 23.8 |
| acc9 | H: speech copies 1-3, folds + all-data | H: copies 4-5, transcripts of train and public | H3 fold 3 (0.6 h) | about 24 |
| **Total** | | | | **about 215-221 of 270** |

- 15 sessions start at the reset; the three free slots on acc4-acc6 are the reserve for a W3 session that fails in
  its first hour, and run the DN folds in W4 if nothing failed.
- No account passes 27 h; every account keeps at least 3 h.

Other cases (decided Fri 00:30 and Sat 06:00, no new choice needed on the day):

| Case | acc2 | acc3 | main | acc8 | acc4-acc6 | acc7 |
|---|---|---|---|---|---|---|
| 2: drills kept, notes not ready | D ×4 | idle (reserve) | idle (reserve) | D ×4 more | idle (reserve) | D fold 3, C2 |
| 3: drills dropped, notes ready | baseline ×4 more (soup-8 with the four already there) | N ×4 more | N ×4 | idle | N folds 1-3 | C2 |
| 4: both absent | baseline ×4 more | idle | idle | idle | idle | C2 |
| View reopened by 0b | as its case | as its case | as its case | view folds 2, 3 | acc6 slot 2: two more view copies | as its case |

In case 4 the final is the eight-copy baseline soup and most of the quota stays unused. That is the honest state of
the idea list, not a scheduling gap: every other idea has failed its check or cannot be judged in time (section 9).

---

## 6. Uploads and lead times

Uploads go one at a time (`kg.py` stages every account in one folder) at 2 kB/s to 1 MB/s, so the order is fixed:

| # | What | To | Size | Start | Needed by | If late |
|---|---|---|---|---|---|---|
| 1 | code with per-fold drills | acc8, acc9 | small | Thu 17:00 | Thu 21:30 | W1 starts later; latest useful start Thu 23:30 |
| 2 | five all-data speech adapters (`outputs/asr-avg5-full-stage`) | acc2 | 679 MB | Thu 17:30 | Fri 08:00 | F0's package run moves to Fri afternoon; latest Sat 12:00 |
| 3 | train audio | acc9 | 767 MB | after 2 | Fri 18:00 | gate H0 fails, Track C closed |
| 3b | open-speech slice (VSV-1100 shards, LSVSC if confirmed): downloaded **inside** the acc9 session from Hugging Face, not through this machine | acc9 session | 12-18 GB | Fri 10:15 (start of H stage 1) | Fri 11:00 | at Kaggle's download speed (tens of MB/s, estimate) about 10-20 min; a gated-access failure closes Track C |
| 4 | 0012's two adapters (`outputs/aux-adapters-dl`) | acc7 | 466 MB | after 3 | Sat 17:00 | C2 scores on Sunday, or the final stays at four copies |
| 5 | code + notes file + Saturday plans | all nine | small | Fri 18:00-22:00 | Sat 06:30 | that account's W3 slot starts late |
| 6 | acc8's four adapters, through this machine | acc2 | 932 MB | Sat 19:15 | Sun 08:00 | F1 uses four copies |
| 7 | Track C speech adapters (only if H3 passes) | acc2 | about 1 GB | Sat 23:15 | Sun 18:00 | F1 keeps today's speech model |

Proof for each: the dataset listing matches the local file sizes, as done on 12 Nov for acc7-acc9.

---

## 7. The Docker phase

The same chain runs twice: for **F0 on Friday** (which also measures every duration on this line) and for
**F1 on Sunday**. Monday 16:00 → 23:59 is the last verification, a rebuild only if the model changed after
Sunday, and the submission.

| # | Step | Who | Where | Duration (estimate) | Check that proves it |
|---|---|---|---|---|---|
| 1 | Export: merge the LLM copies and the speech adapters (`export_models`) | Claude | Kaggle, assembly account | 25 min | `parameters.json`: total < 6B (today 4.97B), LLM < 5B; `sha256.json` written |
| 2 | Package run on all 634 public requests with `solve.py`, the exact `predict.sh` flags, one model pair per T4, offline libraries as in the image | Claude | Kaggle, same session | 50 min | 634 rows, `profile_submission.py` clean (no tool outside installed apps, state hash equal on replay) |
| 3 | Timing from `timing.jsonl` | Claude | — | — | slowest request ≤ 27 s on a T4, none cut by the 28.5 s stop, mean ≤ 10 s. The A30 is 2-2.5× faster (estimate), so this leaves a wide margin |
| 4 | Determinism: the same run a second time | Claude | Kaggle, same session | 50 min | the two submission files are equal on 634 of 634 rows. A difference in free text only is logged (the organisers then average five runs); a difference in calls or hashes blocks the image |
| 5 | Public file to the user, one upload (veto) | user | portal | 5 min | score ≥ 67.2 (69.72 − 2.5); below → this candidate is not submitted |
| 6 | Download the exported LLM (8.4 GB; the speech model only if it changed, 1.5 GB) | Claude, **on the user's go** | this machine | 0.5-3 h | every file equals `sha256.json` |
| 7 | `docker build` (library layers are cached after F0) | Claude, **on the user's go** | this machine | 20-40 min | exit 0; image has no network dependency |
| 8 | Offline smoke: `--network none`, CPU, 2 samples | Claude | this machine | 45 min | both samples finish; their calls equal the T4 run's for the same ids |
| 9 | `docker save | gzip`, sha256 | Claude | this machine | 30 min | checksum written to `docker/README.md` with the filled-in sizes, flags and timings |
| 10 | Drive upload, public link | user | this machine | 3.5 h at 1 MB/s for about 12 GB | the link opens without login; downloaded size equals the local size |
| 11 | Portal form: link + checksum | user | portal | 5 min | confirmation saved |

- **Worst-case chain 1-11: about 9-10 h at 1 MB/s.** It does not fit between Mon 16:00 and 23:59 unless the line
  is faster than about 1.5 MB/s in both directions. Friday's F0 run measures this. This is why F1 is built Sunday.
- **Drive space:** two images are about 24 GB; the free 15 GB is not enough. The user needs about 30 GB free, or F0
  is deleted only after F1's link is verified.
- **Submissions:** F0 is submitted on the portal **Sunday evening** (submission 1), so an entry exists. F1 is
  submitted as submission 2 only after steps 1-10 all pass. After that nothing can be changed, so F1 is not
  submitted with an open check.
- **Fallback:** if F1 fails any check and cannot be fixed by **Mon 18:00**, F0 stays as the entry.
- **Monday 16:00 → 23:59:** 16:00 stop every kernel; if the speech model changed after Sunday (Track C), run
  steps 1-4 (2.2 h), 6 (1.5 GB only), 7-9 (1.7 h) and start the upload by **19:30**; if the upload cannot finish by
  23:00 at the measured speed, the Sunday image is the final one.

---

## 8. Risks and cut-offs

| Risk | Guard |
|---|---|
| A session sits QUEUED | `retry_push.sh` re-pushes; three free W3 slots; after Sat 09:00 a W3 job that has not started moves to W4 |
| A training session must end before it can count | latest start for evidence used in Sunday's selection: **Sat 20:00**; latest start for a model that can still ship: **Sun 20:00** (ends Mon 08:00); nothing starts after **Mon 04:00** |
| An account's second full session fails late | not recoverable on that account (6.8 h left). All-data copies are on three accounts for this reason; a lost pair means that recipe ships with two fewer copies |
| Uploads hang | order and "if late" column in section 6; check the socket state before retrying (IPv4 fix is in `kg.py`) |
| Machine restart kills watchers | rebuild them from `log.md`'s list; `scripts/retry_push.sh` and `scripts/watch_kernel.sh` live in the repo |
| Notes not ready or the Gemini key not topped up | N and DN dropped at Sat 06:00, cases 2 or 4 |
| A new all-data recipe cannot be validated directly | only its fold twin is; the public upload is the veto (below 67.2) |
| Drills copies end at about 1.8 epochs | stated in section 3; if the public veto fires on D, the baseline copies ship |
| fp16 near-ties differ between a T4 and the A30 | cannot be tested here; decoding is greedy and seeds are fixed; logged in the README |
| Track C eats attention | it has its own account and four gates; the first missed gate closes it |

---

## 9. What stays out of this version

| Not this | Why |
|---|---|
| DPO, preference pairs, any push toward asking; weight rescaling; voting between seed copies; beam hypotheses in the view; context hints; synthetic voices; PhoWhisper-large; removing the restating step; label rules | dropped by their own rules (see `log.md`) |
| Gemini-written training conversations (old step 2) | needs a generator through the simulator, two filters, simulated readings, resume across sessions and a same-steps control: three serial waves plus new code, and generated data moved the ask habit twice before |
| Similar solved examples in the prompt (old step 5) | about 900 more prompt tokens on a T4 already at 13.0 of 15 GB, and a copy already hits the 11.2 h cap |
| Longer training, one model on both T4s | training loss is already about 0.06 after two epochs; no measured sign that more steps help; the two-GPU code is on hold |
| A second speech-model family in the view | the view itself is not confirmed on validation |
| Another base LLM | every validated number belongs to Qwen3.5-4B; a new base has no recipe, no folds and no package check inside four days |
| Voting between different recipes | three models took 31 s mean on a T4 (202 of 386 requests over 30 s); a timeout scores 0 |
| Mixing copies of different recipes in one soup | never tested; the final soup uses one recipe |
| TPU sessions | 10-24 h queue and bf16 against the T4's fp16 inside paired comparisons |

---

## 10. First moves

1. **Thu 15:00-21:30 (CPU):** build per-fold drills for folds 1-3 and pass the data gate; write the fold and
   all-data plans; upload the code to acc8 and acc9; start uploads 2-4 of section 6; gate H0 paperwork: release
   dates of VSV-1100 and LSVSC, and LSVSC's licence at its official source.
2. **Thu about 21:00-21:45:** collect folds 1-3, run `compare_cv.py` for the four-fold baseline (0a) and the view
   check (0b); push D fold 1 on acc8 and D fold 2 on acc9 as their slots free.
3. **Fri 00:30:** drills fold-0 verdict with `scripts/review/drills_check.py` (keep or stop the two fold runs);
   **Fri 08:00:** F0 export and package run on acc2.

Needed from the user: the Gemini top-up by Fri 10:00 (about 3 USD); for Track C, accepting VSV-1100's terms on
Hugging Face and a read-only Hugging Face token for the acc9 session by Fri 10:00 (and, if you can, opening the LSVSC
article's "Data Availability Statement", which blocks automated readers); the go for the F0 download and build on
Friday and for F1 on Sunday; about 30 GB of Drive space; one public upload on Sunday; the two portal submissions.

Sources for the corpus check (12 Nov): huggingface.co/datasets/NhutP/VSV-1100, huggingface.co/datasets/doof-ferb/LSVSC,
mdpi.com/2079-9292/13/5/977 (LSVSC article; not readable by script), huggingface.co/datasets/linhtran92/viet_bud500,
github.com/quocanh34/Bud500, huggingface.co/datasets/nguyendv02/ViMD_Dataset.
