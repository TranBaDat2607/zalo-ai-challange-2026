# LifeMate: the path to the highest score, with time ignored

Written 11 Nov 2026 (GMT+7). Plan only: nothing was launched, uploaded or built.

- This file answers "how high can the score go, and by what route" when the 16 Nov deadline is ignored.
- The audit behind it, and the smaller plan that fits before 16 Nov, are in `METHODOLOGY_REVIEW.md`.
- **Measured** numbers come from saved runs (`scripts/review/audit_11nov.py`). **Estimates** are mine and are
  marked.

---

## 1. Where this ends

| | Today | After the whole path (estimate) |
|---|---|---|
| Validation (0012, 386 samples) | 71.57 | 79 to 83 |
| Public | 69.72 | **75 to 78** (range 73 to 79) |
| Chance of 80 or more on public | under 3 % by 16 Nov | about 15-20 % |

- The route is: **sharper measurement → hearing → more training conversations → voting at answer time**, with two
  smaller additions.
- The gains overlap, so they do not add up fully.
- Cost of the whole path: about 450-500 GPU-hours, roughly three weeks of the six accounts' quota (180 h a week).

---

## 2. What the audit says to aim at

All measured on the best validation model (0012, 71.57).

| Pool | Size on validation | What it is |
|---|---|---|
| Hearing | **8.2 points** (12.4 on the unseen-apps half, 4.4 on the other) | words the speech model gets wrong in the latest request |
| Agent, answers that flip between runs | **7.4 points** | decisions the model is unsure about; another copy often gets them right |
| Agent, never solved by any run | **12.8 points** | hard reasoning, labelling habits, label noise |

Details that shape the steps:

- **Hearing is worth more on public than on validation.** The speech models disagree more on public audio than on
  training audio they never saw (+39 % in batch A, +14 % in B, +4 % in C). Perfect hearing would be worth about
  +7 to +12 on public (estimate).
- **The five speech copies share their mistakes.** 57 of the 132 wrong key words are wrong in all five copies. The
  braces offer the right word for only 34 % of misheard key words.
- **Batch C is the agent's problem.** It loses 29 points even with perfect text, and it is 44 % of public.
- **Habits with few examples are not learned.** Two or three training examples of a labelling habit are followed
  0 times of 4 and 0 of 5.
- **Time spans are a missing skill.** Nine such validation requests score 22-37; training has six examples.
- **Training is capped.** Each copy stops at two epochs because a Kaggle session ends at 12 hours.

---

## 3. The steps, in order

| # | Step | Aims at | Validation gain (estimate) | Public gain (estimate) | GPU-hours |
|---|---|---|---|---|---|
| 0 | Cross-validation and the missing baseline | measurement | none | none | about 50 |
| 1 | Hearing: more speech data, a second kind of speech model, more options | hearing 8.2 | +2.5 to +4.5 | +2 to +4 | about 140 |
| 2 | More training conversations, checked on the simulator | flip-prone 7.4, part of the stuck 12.8 | 0 to +4 | 0 to +3 | about 180 |
| 3 | Voting between three models at answer time | flip-prone 7.4 | 0 to +2 | 0 to +1.5 | about 10 |
| 4 | Time and number drills | number/date 2.85 | +0.7 to +1.8 | +0.3 to +1.0 | about 50 |
| 5 | Similar solved examples in the prompt | optional-argument habits 4.75 | 0 to +2 | 0 to +1 | about 50 |
| 6 | Final copies and the package | averaging | +0.5 | +0.5 | about 50 |

Step 4 is cheap and independent, so it runs beside step 1 rather than after step 3.

---

### Step 0. Cross-validation and the missing baseline

**Why first.** A comparison on the 386 validation samples resolves about ±3.3 points. A real +1 looks like
nothing, which is why recent recipes were judged on public instead. The 386 samples have also been used for about
20 decisions, so they are no longer a fresh judge.

**What.**
- Four folds over all 1,545 training samples.
  - Fold 0 is today's split (202 random + 184 from six held-out apps), so old results stay comparable.
  - Folds 1-3 each hold out another group of long-tail apps completely, plus a random share of the rest.
  - Batch A uses only core apps, so it is split at random.
- Every fold needs template conversations for its held-out apps (`scripts/make_synth_held.py` covers six apps
  today; it has to cover all the long-tail apps).
- The speech readings already exist out-of-fold for every training clip.
- The first thing run on it: the validation twin of the 69.72 recipe (`scripts/plans/view_val.json`). The current
  best has never had a validation score.

**Cost.** One fold pair is one session of about 10 GPU-hours. A full four-fold test of a recipe is 40 GPU-hours.

**How it is used.**
- Screen every new recipe on fold 0 (10 GPU-hours).
- Promote to all four folds only if the screen is not negative.
- Noise on four folds: about ±1.7 points (estimate: 3.3 halved by four times the samples).

**Rule for every later step, unless it states its own:** KEEP if the four-fold paired gain is at least +1.0, the
lower end of its 95 % range is above −0.5, and the unseen-apps part is not down by more than 1.0.

**Risk.** None. This is the step that makes the others judgeable.

---

### Step 1. Hearing

Hearing is the largest pool that carries over to new apps and to the private test.

**1a. Train the speech model on far more speech.**
- Today: PhoWhisper-medium with small adapters, trained on 6.8 hours of competition audio. Word errors on latest
  requests are 7.7 %; Southern speech 10.2 %, Central 7.9 %, Northern 6.2 %.
- Change: first fine-tune the whole model on open Vietnamese speech with Southern and Central voices, mixed with
  the competition audio; then run today's fold recipe from that starting point.
- Data candidates: ViMD (about 100 hours, 63 provinces), Bud500 (about 500 hours), LSVSC (about 100 hours), Common
  Voice Vietnamese. **I have not checked their licences or release dates**; the rules need both (open licence,
  released before 26 Oct 2026).
- Check before any agent run (`python -m lifemate.asr_compare`, as for earlier speech changes): on latest requests,
  word errors down with the whole 95 % range below 0, and requests with every key term right up by at least
  2 points.
- Expected: word errors 7.7 % → 6-6.5 % (estimate; PhoWhisper has already seen 844 hours, so this is uncertain).
  By the measured slope (perfect text is +8.2 for 9 points of word errors), that is +1 to +1.5.
- Cost: about 30 GPU-hours for the first stage, about 25 for five models with folds and all-data copies.

**1b. Add a second, different kind of speech model as one more reading.**
- A small model of another family (a Vietnamese wav2vec2, Conformer or Zipformer model, 30-110M parameters;
  release dates and licences to check), fine-tuned on the same folds.
- Its reading joins the five in the braces. A different family makes different mistakes, which is what the 57
  "wrong in all five" key words need.
- Check, cheap (about 3 GPU-hours, `scripts/hearing_analysis/view_check.py`): the right word is offered for at
  least 45 % of misheard key words (today 34 %).

**1c. Show the speech model's runner-up guesses** (beam search, five hypotheses) as further options.
- Check (about 2 GPU-hours): with 1b and 1c together the right word is offered for at least 55 % of misheard key
  words, brace text is at most twice today's, and the added time is at most 1.5 s per request on a T4.
- Letting the language model choose among hypotheses is the method of HyPoradise (Chen et al. 2023).

**1d. Retrain the agent on the new views** and judge it by the Step 0 rule.
- Side measure with little noise: wrong key words after the restating step (0012: 132 on the 386 samples).

**Expected for step 1 as a whole:** validation +2.5 to +4.5, public +2 to +4.

**Risks.**
- More options also mean more wrong picks. The side measure and the rule catch this.
- Parameters: a second speech model adds 0.03-0.11B. See section 5.
- Past lesson: a better transcript alone often did not move the score. This step differs in that the agent is
  retrained on the new views and judged on four folds.

---

### Step 2. More training conversations

**Why.** 1,545 real conversations are very few for the decisions batch C needs. The rules allow other models to
generate training data during development.

**2a. Check first, no GPU: is the big model a better labeller than our agent?**
- Gemini answers the 386 validation samples through the simulator, with the exact said text and a few similar
  real training examples shown.
- Bar: at least **82** (our agent scores 79.78 with the same perfect text).
- If it fails, its answers are worse labels than our own model's, and step 2 is dropped here.
- My chance that it passes: about 50 %.

**2b. Generate.**
- For each real training environment, Gemini writes 3-6 new requests in the style of that batch (A: several
  requests in one, conditions; B: one clear request; C: follow-ups that point back into history, regional speech)
  and solves them through the simulator.
- The mix follows gold: about 71 % act, 14 % ask, 8 % read-only, 7 % nothing.
- Kept only if the conversation runs cleanly and passes two filters:
  - three separate Gemini runs end in the same final state;
  - the calls follow gold's measured habits (an ask names one parameter and comes last; contact searches use the
    stored name; optional arguments as that batch uses them).
- A conversation generated from a held-out sample's environment is held out with it.
- No audio exists for these, so their views are simulated from real readings (`view.ReadingsBank`, already built).
- Target: 5,000-10,000 conversations. No reasoning text is written by Claude; Gemini writes requests and calls.

**2c. Lift the training cap.**
- Today a copy needs 11.2 hours for two epochs. With two to three times the data it needs 25-35 hours.
- `train.py` has to resume across sessions (adapter, optimiser and schedule state).
- A control is needed: today's data trained for the same number of steps. Otherwise "more data" cannot be told
  from "more training".

**Detection and rule.**
- Screen on fold 0 against the control: gain at least +1.5 and batch C up. Then the Step 0 rule on four folds.
- Watch asks (0012: 44) and repairs (7): generated data can shift the ask habit, as the preference pairs did.

**Cost.** About 36 GPU-hours for the fold-0 screen with its control, about 144 for four folds.

**Expected.** Validation 0 to +4, public 0 to +3. This is the most uncertain step and the most expensive.

**Risk to private.** Medium. Generated labels can carry habits gold does not have. The filters and the fold rule
are the guard; nothing ships without a passed four-fold test.

---

### Step 3. Voting at answer time

**Why.** 7.4 validation points flip between runs. The best answer per sample over 16 saved runs is 84.98 against
71.57 for one model. Averaging weights (the soup) takes part of this; voting between differently trained models
may take more.

**What.**
- Three models trained differently (for example: today's recipe, the step 1 recipe, the step 2 recipe), each
  already an average of copies.
- At every step each model proposes the next call. The call two of three agree on is executed; with no agreement,
  the first model's call.
- Only the chosen call runs on the environment, so the one-environment rule holds.
- The three share one base model; their adapters are swapped in, as the speech package already does.

**Check first, about 2 GPU-hours.** Voting between the two existing fold copies of 0012 and their average, against
the average alone, on the 386 samples. If voting does not beat averaging there, the step is dropped.

**Rule.** The Step 0 rule (answer-time only, so four folds cost a few GPU-hours once fold models exist), plus the
time rule of section 5.

**Expected.** Validation 0 to +2, public 0 to +1.5.

**Risk.** Time. Three models triple the agent's time: about 21 s mean on a T4, about 9-10 s on the organisers' GPU
(estimate). The worst requests would pass 30 s without a guard; section 5 has the guard.

---

### Step 4. Time and number drills

Unchanged from `METHODOLOGY_REVIEW.md`, step 2: about 3,000 generated exercises as a second side task (time spans
to minutes, clock times relative to now, weekdays, chained offsets, money and counts), with computed targets only.

- Expected: validation +0.7 to +1.8, public +0.3 to +1.0.
- Rule: first errors on a number or date argument fall from 16 to 10 or fewer, or `minutes` right reaches 22 of
  28; mean, halves, repairs and asks as in that file.
- Runs beside step 1; it changes neither the prompt nor the speech side.

---

### Step 5. Similar solved examples in the prompt

**Why.** The model ignores labelling habits that have only two or three training examples. Optional-argument
mistakes cost 4.75 points even with perfect text.

**What.**
- For each request, the three most similar training conversations (by word overlap and by the tools installed; no
  extra model, so no parameters) are shown with their gold calls.
- Training uses the same format, never showing a conversation to itself, and drops the examples at random so the
  model still works when nothing similar exists, as on a new app.
- The prompt grows by about 900 tokens; the 16K limit is far away. Time rises by about 10-15 %.

**Rule.** The Step 0 rule, and the unseen-apps part must not fall at all, since new apps get no examples.

**Expected.** Validation 0 to +2, public 0 to +1 (it helps known apps only; 284 of 634 public answers use a new
app).

**Risk.** Medium: the model may copy a wrong example. It changes the prompt, so it needs a full retraining.

---

### Step 6. Final copies and the package

- Four to eight all-data copies of the final recipe, averaged (or three such averages if voting was kept).
- Expected +0.5 on public for four copies against two (measured before: one copy 66.68, three copies 69.00).
- Then the package checks of section 5.

---

## 4. Keeping the gains real for the private test

- **Decisions come from the four folds, never from public.** A public upload is a veto only: one file, and it
  changes the choice only if it scores more than 2.5 below the file it replaces.
- **One change per test.** Each step is judged against the recipe before it.
- **The unseen-apps parts are the stand-in for the private test's new apps.** Every rule has a floor on them.
- **Cheap check before every expensive run.** Steps 1a, 1b, 1c, 2a and 3 each have one. A failed check closes the
  step.
- **No second tries.** A step dropped by its rule is not re-run with small changes until it passes.
- **Nothing from public or private test data is labelled or trained on.** Public is used as inputs only.

---

## 5. The package limits

| Limit | Today | After the whole path |
|---|---|---|
| Total parameters < 6B | 5.14B (5.59B if the whole Qwen checkpoint is counted) | + second speech model 0.03-0.11B, + two more agent adapters about 0.13B (estimate) → at most about 5.38B (5.83B on the strict count) |
| Language model < 5B | Qwen3.5-4B + one merged adapter | + two adapters, still under 5B |
| Time per request, T4, mean | 9.2 s | about 23 s with voting and the extra readings |
| Same on the organisers' A30 (estimate, 2-2.5× faster) | 4-5 s | about 10 s mean |

- **Keep the second speech model at or under about 0.1B**, so the strict count stays under 6B.
- **Time guard for voting:** vote only while the request has used less than 12 s; after that the first model
  finishes alone, and everything stops by 25 s. A timeout scores 0.
- The A30 speed is an estimate. Before any image is submitted, the whole package answers all 634 public requests
  on a T4 and the slowest request is read against the limit.

---

## 6. What stays out, even with unlimited time

| Not this | Why |
|---|---|
| Reward-based training on the simulator | On an already strong fine-tuned model the published gains are small, and rollouts are slow on a T4. Last in line, if at all. |
| Preference pairs, DPO, any push toward asking | Two measured failures (−12.2 validation, −4.2 public). |
| Context hints or re-listening for the speech model | Measured end to end: −0.7 to −1.2. |
| Synthetic voices | No change in word errors when tested. |
| PhoWhisper-large | It leaves no room under 6B for the extra readings, for 0.7 points of word errors. |
| Post-processing rules for labelling habits | +0.30, three samples. Step 5 aims at the same pool with a method that can generalise. |
| Anything trained or labelled on public or private test data | Banned, and the likely source of the 96-99 scores. |

---

## 7. First moves

1. The validation twin of the 69.72 recipe on acc6 (about 10 GPU-hours; the command is in section 8 of
   `METHODOLOGY_REVIEW.md`). It is fold 0 of step 0 and the baseline for everything else.
2. In parallel, with no GPU: the fold design for step 0, the licence and date check of the speech corpora for
   step 1a, and the Gemini labeller check for step 2a (needs your Gemini key).

Only what `METHODOLOGY_REVIEW.md` lists fits before 16 Nov: the twin, the drills, the runner-up options if their
check passes, and four copies. Steps 1a, 1b, 2, 3 and 5 here need more time than that.
