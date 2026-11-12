# LifeMate: independent review and one plan to the private test

Written 11 Nov 2026, times GMT+7. Analysis only: nothing was launched, uploaded or built.
Every number marked **measured** comes from saved runs and is reproduced by
`scripts/review/audit_11nov.py` (section 9). Numbers marked **estimate** are mine.

**Two files.** This one holds the audit and the plan that fits before the 16 Nov deadline. The path to the highest
score with time ignored (estimate: 75-78 public) is in **`improve_plan.md`**.

Models referred to:

| Name | What it is | Validation | Public |
|---|---|---|---|
| 0012 | side-task pair, trained without the 386 validation samples, plain transcript | 71.57 | 67.61 |
| aux-full4 | 0012's recipe on all data, four copies | none possible | 68.71 |
| 0019 (current best) | aux-full recipe + readings view, all data, two copies | **never run** | 69.72 |
| 0012 + perfect text | 0012 answering with what the user really said in the latest request | 79.78 | n/a |

---

## 1. Short answer

- **80 on public is out of reach by 16 Nov.** Even a perfect speech model would put the current agent at about
  77-82 public (estimate from measured validation numbers), and no speech model is perfect.
  My probability for 80 or more: under 3 %.
- **Realistic target: 71-73 public** (range 70-74), which a single upload can show as anything from 69 to 75
  because one public score carries about ±2.5 points of luck.
- **The plan is one line of work:** first measure the current best honestly on validation (it never was), then add
  the two things the audit shows are missing (time and number skills; more speech options, only if a cheap check
  passes), then train four copies of whatever passed and ship that.
- **First step:** the validation twin of the 69.72 recipe on acc6 (about 10 GPU-hours, ready to push).
- **Without the deadline** the same audit points to a longer route (cross-validation, a better and more varied
  speech side, more training conversations, voting at answer time) that I estimate at 75-78 public, with 80 at
  about 15-20 %. It is written out in `improve_plan.md`.

---

## 2. Audit: where the points go

All on the 386 validation samples with 0012 (71.57). "Hearing loss" = score with perfect latest-request text minus
score with heard text. "Agent loss" = 100 minus the score with perfect text. All **measured**.

### 2.1 Hearing against agent

| Slice | Samples | Heard | Perfect text | Hearing loss | Agent loss |
|---|---|---|---|---|---|
| All | 386 | 71.6 | 79.8 | **8.2** | **20.2** |
| Random half (apps seen in training) | 202 | 77.0 | 81.3 | 4.4 | 18.7 |
| Unseen-apps half | 184 | 65.6 | 78.1 | **12.4** | 21.9 |
| Batch A | 59 | 88.7 | 96.6 | 7.9 | 3.4 |
| Batch B | 135 | 78.0 | 85.2 | 7.2 | 14.8 |
| Batch C | 192 | 61.8 | 70.8 | 9.0 | **29.2** |
| Unseen apps, batch B | 84 | 75.4 | 86.4 | 11.0 | 13.6 |
| Unseen apps, batch C | 100 | 57.4 | 71.0 | 13.6 | 29.0 |
| Seen apps, batch B | 51 | 82.2 | 83.1 | 0.9 | 16.9 |
| Seen apps, batch C | 92 | 66.5 | 70.6 | 4.0 | 29.4 |

What this says:

- **With perfect text the two halves are almost equal (81.3 against 78.1).** The agent handles new apps nearly as
  well as known ones. The gap between the halves is a hearing gap.
- **Hearing hurts three times more on unseen apps** (12.4 against 4.4). On a known app the agent can guess a
  misheard word from habit; on a new app it cannot.
- **Batch C is the agent's problem** (29 points lost even with perfect text), in both halves.

### 2.2 By error type (first place where the answer leaves the gold path)

Points of the 386-sample mean.

| First error | Heard text | Perfect text | Comment |
|---|---|---|---|
| Different tool | 5.37 | 2.63 | half of it is hearing |
| Wrong value in a read: id, name, choice | 3.24 | 1.53 | half of it is hearing |
| Wrong number or date in a write | 2.85 | **2.85** | pure agent skill, hearing changes nothing |
| Wrong value in a write: id, name, choice | 2.07 | 1.30 | |
| Optional argument missing or extra, in a read | 2.73 | 2.59 | labelling habits |
| Optional argument missing or extra, in a write | 2.20 | 2.16 | labelling habits |
| Free text too far from gold | 2.53 | 2.21 | gold wording, little to gain |
| Asked instead of acting, or acted instead of asking | 1.88 | 2.05 | |
| No call at all | 1.30 | 0.52 | hearing |
| Stopped early, skipped, inserted or extra calls | 3.06 | 1.96 | |
| Other (number or date in a read, ask with the wrong parameter) | 1.21 | 0.43 | |
| **Total** | **28.4** | **20.2** | |

Other cuts:

- **Wrong final state against right state with different calls.** Heard: 74 samples lose 19.2 points on a wrong
  state, 70 samples lose 9.3 points with the right state. Perfect text: 45 samples / 11.7 points and
  67 samples / 8.6 points. Hearing costs states; call-shape habits cost about 9 points whatever is heard.
- **Number of gold calls** (heard → perfect text): 1 call 81.0 → 86.1; 2 calls 64.2 → 77.2; 3 calls 72.2 → 79.9;
  4 calls 67.7 → 72.8; 5 or more 61.6 → 68.3.
- **Answer type** (heard → perfect text): act 71.5 → 79.2; ask 67.2 → 77.0; read-only 60.9 → 78.6; nothing 100 → 100.

### 2.3 Three findings that were not in the log

1. **Mishearing turns into needless questions and empty answers.** With heard text the agent asks the user where
   gold does not, costing 3.7 points; with perfect text 1.6. Needless empty answers: 5 samples with heard text, 2
   with perfect text. So about 3 of the 8.2 hearing points arrive as "ask" or "nothing".
2. **Time spans are a missing skill, not noise.** Requests like "từ bảy rưỡi tới tám giờ mười" (40 minutes) are
   answered 70; "từ hai rưỡi đến ba giờ mười lăm" (45) is answered 75. The model adds the half hour instead of
   subtracting.
   - 9 validation requests have a time span: they score 22 heard, 37 with perfect text.
   - Training outside validation has **6** such requests, and the template conversations for new apps have **none**.
   - The number-or-date row above (2.85 points) is the same with heard and perfect text.
3. **Labelling habits with very few examples are not learned.**
   - `shopping_list.add` carries `quantity: 1` in batch B: 3 training examples; the model follows it 0 times of 4.
   - An empty `contacts.search` before an e-mail draft: 2 training examples; followed 0 of 5.
   - A one-hour `end` on batch-B calendar events: 15 of 16 in training; followed 5 of 11.
   - The state-safe rules from 7 Nov, replayed on 0012, change 3 samples (+0.30). Not worth shipping.

### 2.4 Stability

- Taking, for each sample, the best of the 16 saved validation runs gives 84.98 (0012 alone: 71.57). Most of those
  runs are weaker models. This is not reachable, but it shows how many answers flip between runs.
- 67 samples (12.8 points) were never solved by any run, perfect text included. That is the hard floor of this model
  family, label noise included.
- So of the 20.2 agent points, about 12.8 are stuck and about 7.4 flip. Averaging copies works on the second part,
  which is why the soup has been the most reliable gain so far.

---

## 3. Public against validation, and how far validation can be trusted

### 3.1 What differs (all measured unless marked)

| | Validation (386) | Public (634) |
|---|---|---|
| Batch mix A / B / C | 15 / 35 / 50 % | 24 / 32 / 44 % |
| Requests on apps with no real training data | 184 (six apps held out by us) | 284 answers call one of the 11 public-only apps |
| Did the speech model ever hear those apps? | yes (speech folds are random) | **no** |
| Speech models disagreeing, braces per 100 words, batch A | 4.37 | **6.07** |
| same, batch B | 8.90 | 10.14 |
| same, batch C | 10.58 | 11.00 |
| Same model, 0012 | 71.57 (73.4 at the public batch mix) | 67.61 |

- **Public is about 6 points harder than validation at the same batch mix** (73.4 against 67.61 for the same pair).
- **Public audio is harder for the speech models than training audio.** The public readings come from models that
  saw all training data, and they still disagree more than fold models do on clips they never saw: +39 % in
  batch A, +14 % in B, +4 % in C. Where the readings disagree, the word is right 62 % of the time; where they agree,
  98 %. This corrects a line in `log.md` ("fewer braces on public"): that holds over all clips, not for the latest
  request.
- **Public batch B ends in a question 14.0 % of the time; training gold for batch B does so 4.6 % of the time.**
  With finding 1 above, this suggests 15-20 needless questions in public batch B alone. It cannot be checked without
  labels, and nothing in the plan is tuned on it.

### 3.2 How validation gains have carried over

| Change | Validation | Public |
|---|---|---|
| Side task (0008 → 0012, fold pairs) | +4.85 | +2.54 |
| Name masking + two-copy soup + five-copy speech (fold2 → 0008) | +4.45 | +2.4 to +4.0 |
| Readings view | not measured | +1.0 (two copies against four) |

Working rule: **a validation gain shows up about half to three quarters on public.**

### 3.3 Trust

- **Use validation for:** deciding whether a change is real, with the unseen-apps half as the stand-in for new apps.
- **Do not expect from it:** the public number. Validation flatters hearing on new apps (the speech folds heard
  those apps) and, in the other direction, it hides skills that sit only in held-out apps: every gold `minutes`
  argument is in a held-out app, 28 validation samples and none in fold training.
- **Noise:**
  - a paired comparison on the 386 samples resolves about ±3.3 points (95 %), about ±5 on one half;
  - one public score carries about ±2.5 (estimate, from how many rows differ between two files);
  - so a +1 change cannot be proven by either score alone. Each step below therefore also has a narrow, low-noise
    measure of the exact thing it changes.
- **For private:** the hidden test almost surely comes from the same generator as public. Expect the public level
  or slightly below it. If private brings apps that even the public catalogue lacks, the unseen-apps half is the
  better guide.

---

## 4. Can public reach 80 by 16 Nov?

| Quantity | Value | Kind |
|---|---|---|
| Current public | 69.72 | measured |
| 0012 on validation / on public | 71.57 / 67.61 | measured |
| 0012 at the public batch mix | 73.4 | measured |
| 0012 with perfect latest text, validation | 79.78 (+8.21, 95 % +5.1 to +11.5) | measured |
| same at the public batch mix | 81.6 | measured |
| Perfect hearing on public, current all-data model | **77 to 82** | estimate |
| Share of the hearing loss a text-side fix can win back | at most a third | estimate |
| Agent points that flip between runs / are stuck | 7.4 / 12.8 | measured |

How the 77-82 is built: 81.6, minus between 0 and 5.8 (the public gap, depending on how much of it is hearing),
plus about 1 for training on all data.

**Reading:**
- 80 needs **+10.3**. Perfect hearing alone is worth about +7 to +12 on public and is not attainable: the readings
  view, the best hearing idea so far, gave about +1.
- The agent side offers about 7 flip-prone points on validation, of which averaging and targeted data can take
  perhaps 2-3, so +1 to +2 on public.
- **Combination that would reach 80:** near-perfect hearing plus 3 agent points. No step available in five days
  gets near the first.

| Outcome on public | My probability |
|---|---|
| 80 or more | under 3 % |
| 75 or more | about 10 % |
| 72 or more | about 45 % |
| below 69.72 after the plan | about 15 % (public luck included) |

**Realistic target by 16 Nov: 71-73 public, and a private score close to it.** With time ignored, the estimate
rises to 75-78 (`improve_plan.md`).

---

## 5. The methodology that fits before 16 Nov

**One line of work: validate first, add what the audit shows is missing, then average.** Four steps, in rank order.
Each has its rule fixed here, before any run. These four steps are also the start of the longer route in
`improve_plan.md` (its step 0 baseline, step 4, step 1c and step 6).

Quotas read 11 Nov (reset Sat 14 Nov 07:00): main 9.18 h, acc2 6.21, acc3 5.60, acc4 7.80, acc5 5.01, acc6 17.39.
After the reset: 30 h on each of the six accounts, two sessions at a time per account.

### Step 1. The measuring stick: validation twin of the 69.72 recipe

- **What:** the readings-view recipe trained without the 386 validation samples (two copies), scored on them.
  The plan exists (`scripts/plans/view_val.json`); it was pushed and deleted on 10 Nov.
- **Why first:** the current best has no validation score. It was kept on a +1.0 public difference, inside public
  noise. Every later step needs it as the paired baseline.
- **Expected gain:** none by itself. It tells whether the view is worth +1.5 to +3.5 on validation as planned.
- **Cost:** about 10 GPU-hours on acc6 (training 9.2 h, scoring 0.5 h), 10.5 h wall time. acc6 keeps its current
  code build, so the twin matches the 69.72 model.
- **Step 1b, about 1 GPU-hour on acc6, right after:** the twin answers the 386 samples twice more
  (`scripts/plans/view_val_diag.json`): with perfect latest text (how much hearing loss is left after the view) and
  with the plain transcript (what the braces add at answer time).
- **Detection:** `scripts/compare_dpo.py outputs/<run>/view_eval --bar 72.57` (paired bootstrap against 0012,
  ±3.3). Low-noise side measure: key words broken and fixed by the restating step (0012: 24 broken, 33 fixed).
- **Rule (the one already written in `ASR_IMPROVEMENT_PLAN.md`):**
  - mean ≥ 72.57, neither half more than 1.0 below 0012, repairs ≤ 7 → view confirmed;
  - mean between 70.57 and 72.57 → view stays only if broken key words fall below 24;
  - mean below 70.57 → the view is not confirmed; the final recipe goes back to aux-full (four copies exist).
- **Risk to private:** none. It only removes the risk of shipping a change that public luck picked.

### Step 2. Time and number drills (a second side task)

- **What:** about 3,000 short generated exercises, written by a script, never used at answer time:
  a current time plus a spoken fragment, and the value gold would write.

  | Family | Share | Example → target |
  |---|---|---|
  | time span to minutes or hours | 30 % | "từ bảy rưỡi tới tám giờ mười" → 40 |
  | clock time and part of day, relative to now | 25 % | "tối mai bảy giờ" → next day 19:00; "ba giờ" just past at 15:35 → 15:00 |
  | weekdays and relative dates | 20 % | "thứ sáu tuần sau", "hôm trước ngày đó" |
  | chained offsets | 10 % | "trước giờ đó mười lăm phút" |
  | money and counts | 15 % | "ba lăm", "năm chục ngàn", "triệu rưỡi" |

  - Wording in the three regional styles and as the speech model writes numbers.
  - A convention (for example morning or afternoon for a bare hour) is used only if at least 90 % of the matching
    training gold agrees.
  - Targets are computed values only, with no explanation text, so no reasoning written by Claude enters training.
  - In addition, about 150 of the existing template conversations for new apps are regenerated with time-span and
    relative-date wording (today none has a span), keeping the total at 564.
- **Why:** the number-or-date pool is 2.85 points and does not depend on hearing; time spans score 22-37; training
  has 6 examples. The side-task route is the one that already gave the largest gain (+4.85). Synthetic number
  exercises are a known fix for this weakness (Geva et al. 2020), and training on a side task that is dropped at
  answer time follows Hsieh et al. 2023.
- **Expected gain:** validation **+0.7 to +1.8**; public **+0.3 to +1.0** (lower because validation overstates it:
  `minutes` exists only in held-out apps; public's new apps have `parking.reserve` hours and four date arguments).
- **Cost:**
  - one day of CPU work (generator, `train --drills`, tests);
  - after the reset, one validation session (12 GPU-h, acc2) and two all-data sessions for four copies
    (24 GPU-h, acc4 and acc5), all in parallel, 12 h wall time;
  - the drills take about 4 % of training time, so all-data runs reach about 1.93 epochs instead of 2.0.
- **Detection:** paired against the Step 1 twin (±3.3, too coarse for +1 alone), plus two narrow measures:
  - validation samples whose first error includes a number or date argument (0012: 16 heard, 13 with perfect
    text; 10 of the 16 are in the unseen-apps half);
  - gold `minutes` arguments right (0012: 17 of 28 heard, 20 with perfect text).
- **Rule:** KEEP if
  - the first measure falls by at least a third **or** `minutes` right reaches 22 of 28, **and**
  - the mean is not more than 0.5 below the twin, **and**
  - neither half is more than 1.0 below, **and**
  - repairs rise by at most 2 and asks by at most 10.

  Otherwise DROP, with no second try.
- **Risk to private:** low. The skill does not depend on the app, value formats come from training gold, and the
  answer-time prompt is unchanged. The one risk, drills crowding out the main task, is what the mean rule guards.

### Step 3. More options from the speech model (only if two checks pass)

- **What:** today the braces show where the five speech copies disagree. They offer the right word for only 34 %
  of the misheard key words (214 of 629, measured), and 57 of 132 wrong key words on validation are wrong in all
  five copies. Step 3 adds the speech model's own runner-up hypotheses (beam search, five hypotheses of the averaged
  model) as further options in the same brace format. Letting the language model choose among several hypotheses is
  the method of HyPoradise (Chen et al. 2023) and Ma et al. 2023; the readings view is already a small version.
- **Check A (from Step 1b, free):** hearing loss left after the view is at least 4.0 points. Below that, hearing is
  mostly solved for this route and Step 3 is dropped.
- **Check B (about 2 GPU-hours on acc3, which holds the fold speech models):** decode the 1,545 training requests
  out-of-fold with five hypotheses, rebuild the views, and measure with `scripts/hearing_analysis/view_check.py`.
  Pass if
  - the right word is offered for at least **50 %** of misheard key words (today 34 %),
  - brace text is at most twice today's (+2.9 words per request), and
  - the added time is at most 1.5 s per request on a T4.
- **If both pass:** one validation session and one or two all-data sessions in the same wave as Step 2 (stacked on
  the drills recipe), 24-36 GPU-h on main, acc3 and acc6's second slot.
- **Expected gain if it passes:** validation **+0.5 to +2.0**; public **+0.3 to +1.5**. My probability that both
  checks pass: about 40 %.
- **Detection:** paired against its parent twin; side measure: key words wrong after restating (0012: 132).
- **Rule:** KEEP if mean ≥ parent twin + 1.0, neither half more than 1.0 below, wrong key words after restating
  down by at least 15 %, time within the limit. Otherwise DROP.
- **Risk to private:** medium. More options also mean more wrong picks, and beam decoding adds time. It ships only
  with a passed twin.

### Step 4. Four copies of the recipe that passed, then the package

- **What:** four all-data copies (seeds 2026-2029) of the highest recipe that passed its rule, averaged into one
  adapter. They are trained in the same wave as the twins, so nothing waits.
- **Expected gain:** **+0.5 public** (0 to +1) for going from two copies to four.
  Measured before: one copy 66.68 → three copies 69.00 on public; two-copy soup +2.4 on validation. Averaging
  fine-tuned copies is the model-soup result (Wortsman et al. 2022); LMSYS 2024's winner averaged LoRA adapters the
  same way.
- **Cost:** two sessions per candidate recipe (24 GPU-h each), in parallel after the reset.
- **Detection:** not validated on its own; the twin validates the recipe. The public upload is a second check.
- **Risk to private:** low.

### Sum of the plan (public, estimates)

| | Low | Middle | High |
|---|---|---|---|
| Today | 69.72 | 69.72 | 69.72 |
| Four copies | 0 | +0.5 | +1.0 |
| Drills | 0 | +0.6 | +1.0 |
| Speech options (40 % chance it runs) | 0 | +0.3 | +1.5 |
| **After the plan** | **about 70** | **about 71.5** | **about 73** |

---

## 6. Keeping it honest for the private test

### 6.1 Rules of the process

- **No choice is made by comparing public scores.** Each recipe is kept or dropped by its twin on the 386
  validation samples, with the rules of section 5.
- **The unseen-apps half is the stand-in for new apps.** Every rule has a floor on it.
- **Public is a second check, with one use:** a veto. Exactly one file is uploaded, the chosen one. If it scores
  below 67.2 (69.72 minus 2.5), the choice falls back to the parent recipe. Any other score changes nothing.
- **One change per twin.** Drills are judged against the view twin, speech options against the drills twin.
- **No training or labelling on public or private data.** Public is used as inputs only (speech readings, the
  catalogue for template conversations), as today.
- **No second tries on validation.** A dropped step is closed. With rules this narrow, re-running until one passes
  would fit the 386 samples.

### 6.2 Choosing the final model

Candidates, in order: R0 = view (or aux-full if Step 1 fails), R1 = R0 + drills, R2 = R1 + speech options.

1. Take the highest recipe whose own rule passed and whose parents passed.
2. Its four all-data copies are averaged with equal weights.
3. If nothing passed: R0 with four copies. Copies 3 and 4 of the view recipe are trained in the same wave as a
   fallback (`scripts/plans/view_full_b.json`, already prepared).

### 6.3 The package, within 6B parameters and 30 s

| Limit | Value now | After the plan |
|---|---|---|
| Total parameters < 6B | 5.14B (5.59B if the whole Qwen checkpoint is counted) | unchanged: copies are merged into one adapter, drills and options add none |
| Language model < 5B | Qwen3.5-4B + one merged LoRA | unchanged |
| Time per request, T4, mean | speech 3.45 s + agent 5.75 s ≈ 9.2 s (your "about 10 s") | +1.5 s at most if Step 3 ships |
| Time per request, T4, worst seen | 8.2 s + 14.6 s ≈ 23 s | same |
| Same on the organisers' A30 (estimate, 2-2.5× faster) | about 4-5 s mean, 10-12 s worst | same |

- The A30 speed is an estimate, and a timeout scores 0. Keep the agent's time budget so that it stops and returns
  what it has by 25 s. Do not spend the spare time on extra passes.
- Keep greedy decoding, fixed seeds and the reference linear-attention path, as the kernels use.
- Before the image is submitted: the package path (`solve.py`) answers all 634 public requests on a Kaggle T4, and
  the share of rows equal to the chosen public file is reported. Answer-time readings differ slightly from saved
  ones (87 % of views matched in the 10 Nov bench), so some rows will differ; below 80 % equal rows means something
  other than the readings changed and must be found before submitting.

---

## 7. What not to do, and why

Rows marked "not before 16 Nov" are ruled out by the deadline only; `improve_plan.md` takes them up.

| Not this | Why |
|---|---|
| Judge a new recipe on public only | Each such test cost 12 GPU-hours and gave a number with ±2.5 of luck. Pairs (−4.2) and weight arithmetic were caught only because they were large failures; a +1 cannot be seen. |
| Preference pairs, DPO, any push toward asking or acting | Both runs moved the model toward asking (−12.2 validation, −4.2 public). Needless asks are already a cost. |
| Post-processing rules for labelling habits | Replayed on 0012: 3 samples, +0.30. |
| Context hints or re-listening for the speech model | Measured end to end on 5 Nov: −0.7 to −1.2, worse on unseen apps. |
| Synthetic voices, hard-example speech training, PhoWhisper-large | No measurable change; the large model risks the 6B limit for 0.7 points of word errors. |
| Large-scale generated conversations from a big model (not before 16 Nov) | Training already hits the 11.2 h cap at two epochs, and the labeller has to be checked first. `improve_plan.md` step 2. |
| A speech model trained on outside speech data, or a second kind of speech model (not before 16 Nov) | Licence checks, data preparation and a new set of fold readings do not fit in five days. `improve_plan.md` steps 1a and 1b. |
| One model trained on both T4s | It halves the copies per session. Averaging copies has measured gains; longer training of one copy has none measured. |
| Similar solved examples in the prompt, voting between models at answer time (not before 16 Nov) | Each changes the prompt or multiplies the time and needs its own twin; there is one training wave left. `improve_plan.md` steps 5 and 3. |
| Removing or changing the restating step | Worth +7.7 on public. |
| Pseudo-labels or any training on public audio | Forbidden by the rules. |
| Chasing the 96-99 scores | They are not reachable by a rule-abiding system; perfect hearing alone would give about 80. |

---

## 8. Calendar and commands (nothing runs before your go)

### Before the reset

**Wed 11 Nov, on go: Step 1 on acc6** (17.39 h left; uses about 10; the code dataset on acc6 is not re-uploaded).

```bash
bash scripts/retry_push.sh acc6 thangnd11 view-val2 \
  "--hours 12 --dataset thangnd11/lifemate-readings" scripts/plans/view_val.json 11.6
# when COMPLETE (Thu 12 Nov, about 10 h later):
python scripts/kg.py --account acc6 collect view-val2
python scripts/compare_dpo.py outputs/view-val2/view_eval --bar 72.57 --out outputs/view-val2/decision.json
LIFEMATE_DATA=$PWD/train+public_test/train+public_test python scripts/first_error.py outputs/view-val2/view_eval
```

**Thu 12 Nov: Step 1b on acc6** (about 1 h; needs the 0.6 MB `lifemate-oracle-text` dataset uploaded to acc6).

```bash
python scripts/kg.py --account acc6 push --hours 1.5 \
  --from-kernel thangnd11/lifemate-view-val2 \
  --dataset thangnd11/lifemate-readings --dataset thangnd11/lifemate-oracle-text \
  view-val-diag jobs -- --plan "$(tr -d '\n' < scripts/plans/view_val_diag.json)" --deadline-hours 1.2
# (use the slug the retry helper printed if it had to retry, e.g. view-val2-r2)
```

**Thu 12 Nov: Step 3 check B on acc3** (5.60 h left; about 2 h). Needs a small addition to `view_bench.py`
(five hypotheses per latest clip, saved per fold); its plan file gets written together with that change.

**Wed-Fri, CPU only:** `scripts/make_drills.py`, `train --drills`, tests (the encoded data must be identical when
the flag is absent), regenerated template conversations, and, if check B passes, the option builder in `view.py`
and `solve.py`.

**Fri 13 Nov, on go:** upload the new code build, the readings and the slim data to acc2, acc4, acc5, main and acc3.
acc6 keeps the old build for the fallback copies.

The other accounts' pre-reset hours (main 9.18, acc2 6.21, acc4 7.80, acc5 5.01) stay unused on purpose: a fold
pair needs 9.7 h in one session and no validated job fits the rest.

### The wave: Sat 14 Nov 07:15, all in parallel, ends about 19:30

| Account | Run | Purpose |
|---|---|---|
| acc6 | `view_full_b.json` (prepared) | fallback: view copies 3 and 4 |
| acc2 | drills twin (fold pair + scoring) | decides Step 2 |
| acc4 | drills, all data, seeds 2026 / 2027 | final copies |
| acc5 | drills, all data, seeds 2028 / 2029 | final copies |
| main | drills + options twin (only if Step 3's checks passed) | decides Step 3 |
| acc3, acc6 second slot | drills + options, all data, four copies (only if passed) | final copies |

At most 8 sessions, about 92 of the 180 GPU-hours.

### After the wave

- **Sat 14 Nov, 19:30-22:30:** collect, apply the rules of section 5, choose by section 6.2, run the chosen
  four-copy soup on public (2 h, the `public_view4.json` pattern). File checked and named for your upload.
- **Sun 15 Nov:** your upload (veto check only). Export and Docker build on your go; the package path timed on all
  634 public requests on a T4.
- **Mon 16 Nov:** spare day. Submit the image by about 18:00, not 23:59.

---

## 9. How the numbers were made

```bash
export LIFEMATE_DATA=$PWD/train+public_test/train+public_test
python scripts/review/audit_11nov.py                          # sections 2, 3 and 4
python scripts/first_error.py outputs/notes-aux/aux_eval      # first errors, heard text
python scripts/first_error.py outputs/stage0-latest/oracle_latest   # first errors, perfect text
python scripts/eda/post_rules.py outputs/notes-aux/aux_eval   # habit rules on 0012: +0.30
```

- Runs used: `outputs/notes-aux/aux_eval` (0012), `outputs/stage0-latest/oracle_latest` (0012 with perfect latest
  text), the 16 saved validation runs with all 386 samples, `outputs/public-view2/submission_public_view2.jsonl`,
  and the twelve readings files in `outputs/readings/`.
- Public was used through its inputs and our own outputs only. Nothing under `public_test_environment/` was read.
- Quotas: `python scripts/kg.py --account NAME quota` for all six accounts, 11 Nov.
- Not measured, stated as estimates: every public gain in section 5, the A30 speed, the public noise, and the
  perfect-hearing public range.

### Sources relied on

- Wortsman et al., "Model soups: averaging weights of multiple fine-tuned models improves accuracy without
  increasing inference time", ICML 2022 (Step 4).
- Hsieh et al., "Distilling step-by-step", ACL 2023 (the side-task mechanism, Step 2).
- Geva, Gupta and Berant, "Injecting numerical reasoning skills into language models", ACL 2020 (generated number
  exercises, Step 2).
- Chen et al., "HyPoradise: an open baseline for generative speech recognition with large language models",
  NeurIPS 2023; Ma et al., "Can generative large language models perform ASR error correction?", 2023 (Step 3).
- LMSYS Chatbot Arena 2024, first-place write-up: fold LoRA adapters averaged into one model (Step 4).
- The method survey already in `log.md` (9 Nov) for the families ruled out in section 7.
