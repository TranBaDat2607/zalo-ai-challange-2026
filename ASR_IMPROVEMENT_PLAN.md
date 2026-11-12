# Hearing improvement plan (speech-to-text)

Written 10 Nov 2026 (GMT+7). The numbers come from the best validation model, **0012 (71.57)**, on the 386 validation
requests, and from the step-probing runs of today (2,318 requests of training samples). How each number was measured
is in the appendix. Stage 0 has been run; its result is the next section. Stages 1 and 4 have code ready (status
below); the Stage 3 screen and the Stage 4 timing test run on Kaggle now (10 Nov, 22:15).

---

## Stage 0 result (10 Nov, 17:50)

Your 71.57 model answered the 386 validation requests with what the users actually said instead of what it heard.

| | Heard text (today) | Perfect text | Gain |
|---|---|---|---|
| All 386 requests | 71.57 | **79.46** | **+7.90** (95 % range +4.7 to +11.2) |
| Random half (202) | 76.97 | 80.77 | +3.80 |
| Unseen-apps half (184) | 65.63 | 78.02 | **+12.39** |

- **It passes the go/no-go bar (76.57), so the plan continues.**
- **Perfect hearing is worth about 8 points.** That is about half the earlier rough estimate (~17), but well above
  the bar.
- **Hearing matters most on apps the agent never trained on:** +12.4 there against +3.8 on the random half.
- **Where the gain comes from:**
  - Requests with a misheard key word: about two thirds of it (+5.2 points).
  - Requests where only other words were misheard: one third (+2.7 points). So "minor" words do matter.
- **With perfect text, the restating step copies the request exactly** in 350 of 386 requests (91 %). With heard text
  it does so in only 146 (38 %). It changes words because its input is noisy, and that is what the view addresses.
- **Perfect text also made 16 requests worse** (−2.45 points), through the agent's own wobble when its input
  changes, while 50 got better (+10.34). Any hearing change will carry this wobble, so its result needs the paired
  test.
- **Version (b), only the latest request perfect:** **79.78 (+8.21)**, the same as every turn perfect (79.46). Hearing
  earlier turns perfectly adds nothing, so the whole gain sits in the latest request.
  - **Change made because of this:** the view now goes on the latest request only. Earlier turns keep the plain
    transcript, as today.
  - **What it saves:** half the extra prompt length (+16 tokens on average instead of +32), and at answer time only
    the latest clip needs the five extra readings.

## Stage 1 status (10 Nov, 18:30)

**Built and tested:** the view builder, one piece of code shared by training, the validation run and the final
package.

**Measured on all 5,036 training recordings** (these numbers were measured with views on every turn; the view is now
on the latest request only, see Stage 0 (b)):
- Braces appear in 80 % of latest requests, about 2 per request.
- Inside braces, the main reading is right 56 % of the time and another option 18 % of the time.
- Outside braces, words are right 98 % of the time.
- On the public test, braces appear in 65 % of clips. That is fewer, as expected, because the full models agree more.

Example (validation): said "...mai nếu mưa thì huỷ cái lịch **khám** răng, nhắn SMS cho bố **biết**...", view
"...huỷ cái lịch {sáng|khám} răng, nhắn SMS cho Bố {Bít|biết|Bết|Tí}...".

**Training examples without recordings** (the template conversations for unseen apps) get views that replay how the
real readings heard each word.
- Checked on validation texts the replay had never seen, these views look like the real ones.
- A first, simpler simulation made braces twice as helpful as real ones, so it was replaced.

**Cost:** with views on the latest request only, prompts grow by about 16 tokens on average (+0.8 %; worst case
+81). With views on every turn, one more of the 1,159 training conversations went over the length limit (8 against
7); with the latest-only view it can only be fewer.

**Stage 2 started (10 Nov, 23:24), without waiting for the reset:** the new account acc6 has 30 hours.
- The validation run was removed at your request (23:39); the view is judged on the public score instead.
- The all-data run (`lifemate-view-full-r2`, running since 23:31) should end about 11:00 on 11 Nov; its public run
  follows automatically, with the file about 13:00.

**Stage 4 started:** the final package must run all five speech models at answer time.
- **First design, too slow (10 Nov, 19:20).** One base model with the five adapters attached but not merged took
  17-46 s per request on a T4, about 19 times today's 1-2.5 s. Unmerged adapters add many tiny GPU steps per word, and
  that cost dominates for short clips.
- **Second design (10 Nov, 21:50).** The averaged reading comes from today's merged model, unchanged. For the latest
  request only, a spare copy of the base model gets one adapter merged in at a time, five times. Each pass then runs at
  full speed; a switch is one quick weight update.
  - A test shows the switched weights equal each adapter merged on its own, exactly, with no drift after many switches.
  - Cost: about 5 GB of GPU memory instead of 1.5 GB; the package stays at 5.14B parameters.
- **Second design measured (10 Nov, 22:50):** the switching works (0.08 s per switch, 5.3 GB). But the five single
  readings of the latest request still added 7.4 s per request on a T4 (max 18.8 s), against 1.8 s for today's step.
  The latest request is the longest clip, and plain decoding needs one model pass per word piece.
- **Third step, measured (10 Nov, 23:20): speed solved.** The single readings now use the main reading as a draft.
  The model checks up to 24 word pieces in one pass and decodes normally only where it disagrees: about 7 passes
  instead of 49 per reading.
  - The five readings now add 1.6 s per request on a T4 (was 7.4 s), 5.5 s at worst (was 18.8 s). That is about
    +0.7 s on the A30, close to the plan's +1 s.
  - The text is the same as plain decoding for 99 % of readings; the rest differ inside mumbled stretches.
- Readings at answer time match the saved ones on about 95 % of clips; the rest differ because the saved readings
  were decoded in larger batches. Views match on 87 % of latest requests.
- The package code is ready: the export saves the base model and the five adapters, and the Docker script switches to
  the view when they are present.
- The validation and public runs do not need this code, because they use readings already saved.

**Stage 3 screen: failed, dropped (10 Nov, 23:00).** exp7's three fold models trained one more round with key words
counted 3x and the misheard clips repeated (about 700 per fold, so each round was 21 % longer).
- **Result:** key terms right 73.9 → 74.4 % (the rule needs +2 points), word errors 9.21 → 9.43 % (barely inside "not
  worse"), earlier turns unchanged. Names improved a little, numbers got a little worse.
- **Why it did little:** each fold model had already learned these clips in its five training rounds, so the clips
  other models misheard were not hard for it. Weighting key words from the start of training might work, but it
  costs about 20 GPU-hours for all five models, for an expected +0.3 to +1.
- Stage 2 therefore uses today's readings.

How the screen was set up:
- Key words are the same ones the score analysis uses: words of the calls' arguments, numbers, time words. They make
  up a quarter of all words.
- Today's baseline on latest requests: key terms right 73.9 %, word errors 9.21 %. The rule, fixed before the run:
  key terms right +2 points or more, word errors not worse, earlier turns no worse by more than 0.3 points.
- Also measured: today 34 % of the main reading's misheard key words are offered in a brace. This share should not
  drop.

---

## The short version

- **The biggest recoverable loss is not the speech model itself, but how the agent uses what it hears.**
  - The agent hears one transcript and cannot tell which words are shaky.
  - Its first step, restating the request, fixes about as many key words as it breaks: 121 fixed and 125 broken on
    training requests.
  - 94 of the 125 broken words had been heard correctly by all five speech models.
- **The five speech models already know where they are unsure.**
  - Where all five agree on a word, it is right 98 % of the time.
  - Where they disagree, it is right only 62 % of the time.
  - 80 % of all wrong words sit in the 16 % of words where they disagree.
- **Plan: show the agent where the speech models disagree.** At those points it sees the alternatives, for example
  "{thứ|thôi|tối} mai bảy giờ". Then retrain the agent with the same recipe.
  - Training data for the agent already exists: five held-out readings of every training clip.
  - Size: under the 6B limit (about 5.1B).
  - Speed: about +1 s per request on the organisers' A30.
- **Expected gain:** about +1.5 to +3.5 points. The upper bound of what it can reach on validation is about 6.5.
- **Your hard-example idea:** extra speech training on the misheard words. It fits a smaller part of the loss:
  words that no speech model hears right, which are mostly common words (numbers, times, everyday words). It is
  Stage 3: cheap, expected +0.3 to +1.
- **Order:**
  - Stage 0: measure what perfect hearing would be worth. About 1 GPU-hour.
  - Stage 1: build the code. No GPU.
  - Stage 3: speech training. About 4 GPU-hours, can run before the quota reset.
  - Stage 2: agent retraining, after the 14 Nov 07:00 reset. It needs a 12-hour session.

---

## 1. Where the points go today (0012, 71.57; 28.43 points lost)

The agent works from its own restated request, its first step, not from the raw transcript. The table groups the
386 validation requests by how that restated request compares with what the user actually said:

| The agent's restated request | Requests | Average score | Points lost |
|---|---|---|---|
| Exactly right | 146 | 87.0 | 4.9 |
| Only minor words wrong | 164 | 70.4 | 12.6 |
| A **key word** wrong | 76 | 44.6 | 10.9 |

**Key word** means a word that appears in the correct call's arguments, or any number or time word.

The middle row is not all hearing loss. Some of its requests fail for agent reasons (wording, conventions). But some
"minor" words do matter, so hearing has a share of that row too. For example:
- "vendor" decides which e-mail to open;
- "giữ chỗ" heard as "ghi chú" changes which book is chosen.

**How much of this is really caused by hearing** was not measured when this section was written. The earlier
estimates (14.6 points on misheard requests, about 17 points from a regression) come from correlations. Harder
requests are both misheard more and failed more, so those figures may be too high. Stage 0 has since measured it
directly: 7.9 points (see the top).

## 2. What earlier speech work taught us

| Change (date) | Effect on transcripts | Effect on the score |
|---|---|---|
| Fine-tuning PhoWhisper-medium (1 Nov) | word errors ~28-39 % → 8.9 % | made the whole system work |
| Five models averaged into one (6 Nov) | latest-request word errors 9.2 → 7.5 %, key terms right 73.9 → 78.1 % | no measurable change (−0.10) |
| Context hints to the speech model (5 Nov) | key terms right 73.9 → 79.9 % | −0.7 to −1.2, not kept |
| Synthetic voices (5 Nov) | no change | not kept |
| More training epochs (medium10) | within noise | — |
| PhoWhisper-large (1 Nov) | 8.1 vs 8.8 % on one fold | not used: may break the 6B limit |

**Lessons:**
- Better transcripts in general do not move the score.
- Even fixing key words did not show up in the score. When the input text changes, borderline requests flip both
  ways, and about 26 such flips decided each result.
- So a hearing change has to be large on the words the calls depend on, or it will not be visible on 386 requests.

## 3. Three new findings (today)

### 3.1 The five speech models know where they are unsure

Five held-out readings exist for every training clip: exp7, medium10, B, s2027, s2028. "Held-out" means each clip
was transcribed by models that never trained on it. Over all 5,036 clips, comparing each word of the current
(averaged) transcript with what was said:

| Where the word sits | Share of words | Right |
|---|---|---|
| All five readings agree | 84 % | **98.2 %** (key words 98.8 %) |
| The readings disagree | 16 % | **62.4 %** (key words 82.0 %) |

So 80 % of the wrong words sit in the small set of disputed words. Today the agent gets one text with no such
signal.

### 3.2 The restating step fixes as many key words as it breaks

On the 2,318 training requests from today's probing runs, the agent's restatement:
- **fixed 121 key words**:
  - 75 using a word another speech model had heard;
  - 29 from earlier in the conversation or the user profile;
  - 11 from tool results;
  - only 6 by pure guess.
- **broke 125 key words**, and 94 of these had been heard correctly by all five speech models.

On validation it broke 24 key words and fixed 33. The 18 requests where restating only made things worse scored 41
on average and lost 2.7 points. Examples:

| What the user said | What the agent heard | What the agent restated | Score |
|---|---|---|---|
| ...đi bộ được **ba lăm phút** (35 min) | ba lăm phút | ba **mươi** phút (30 min) | 0 |
| Số **Khoa học** mỗi ngày... | khoa học | Số **calo** mỗi ngày | 0 |
| ...rồi Zalo **mã cho** Nhi | mã cho | Zalo **gửi** Nhi | 0.22 |

Why this happens: the agent was trained to turn noisy text into the exact words said. With about 9 % of words wrong
and no hint of which ones, it learned to "fix" words that sound unlikely, including correct ones.

### 3.3 About half of the misheard key words were heard right by some speech model

On the 1,545 latest training requests, 440 key words are wrong in the current transcript. **207 of them (47 %)
were heard correctly by at least one of the five models.** On validation, after restating, the 132 wrong key words
split as follows:

| Case | Key words | Points at stake* |
|---|---|---|
| Heard right, then broken by restating | 26 | 2.5 |
| Right in 1-4 of the five readings (a choice could fix it) | 49 | 4.0 |
| Wrong in all five readings | 57 | 4.5 |

\* Points lost by the requests whose first such error is in that row. This is an upper bound, because a request can
also fail for other reasons.

The words that no speech model hears are mostly **common words**, not names. In the training-request check, 77 of
112 such words occur 10+ times in the training texts (numbers, time words, everyday words); only 22 are rare.
Example: "bốn lít" heard as "một lít" by all five.

## 4. The plan: show the agent where the speech models disagree

### What changes

**Speech side (at inference).**
- Today the five fine-tuned speech adapters are averaged into one model.
- In the plan, the averaged model still writes the main text, and each of the five adapters also reads the clip.
- All six readings run as one batch on the same PhoWhisper-medium base.
- Where all agree, the text is shown as today. Where they disagree, the alternatives are shown in braces.
- Spelling variants (dùm/giùm), fillers, punctuation and digit-vs-word numbers are not shown as disagreements.

**Agent side.**
- The agent sees this view for every user turn (latest request and earlier turns).
- It is retrained with the current best recipe.
- Its restated request is still trained to be exactly what the user said.
- In training, agreed words almost always equal the target (98 %), so the agent learns to copy them and to choose
  only inside braces.

**Examples from validation (the view is built from real held-out readings):**

| Request | What the agent would see | Today |
|---|---|---|
| train_0511, said "**Tối** mai bảy giờ nhắc anh uống canxi..." | "{thứ\|thôi\|tối} mai bảy giờ nhắc anh uống canxi..." | restated "Thứ mai...", score 0 |
| train_1028, said "Số **Khoa học** mỗi ngày..." | "số khoa học mỗi ngày..." (no braces: all five agree) | restated "Số calo...", score 0 |
| train_0789, said "...mình **mai** có mưa không..." | "...mình {nay\|mai} có mưa không..." | restated "nay", score 0 |
| train_1278, said "...**bốn** lít mới đúng" | "...một lít mới đúng" (all five wrong) | unfixable here; Stage 3's target |

**Size of the view:**
- 80 % of latest requests show at least one disagreement, about 2 per request on average.
- A latest request grows by 6.6 words on average (95 % of requests: 23 or fewer).
- Earlier turns grow by 2.8 words.
- Against prompts of about 2,000 tokens, this is negligible.

### Why it should work

- **The breaks (2.5 points):** these were words all five models agreed on. With agreement visible, the agent has no
  reason to change them.
- **The choosable words (4.0 points):** the right word is on screen. Context decides, for example a reminder at
  "tối" (evening) vs the impossible "thứ mai".
- **The training data exists** for all 5,036 training clips, so building it needs no new speech GPU work.

### Gain, cost, how we will see it

| | |
|---|---|
| Upper bound on validation | 2.5 + 4.0 = about 6.5 points (first-error attribution, see 3.3) |
| Realistic | **+1.5 to +3.5 points**: most breaks gone, about a third of the choosable words picked right |
| Detectable? | The paired test on 386 requests separates about ±2.5-3.5, so the upper half of the range will show. A low-noise side measure is reported too: key words broken and fixed by restating on validation (today 24 broken, 33 fixed; expected ≤ 10 broken, ≥ 40 fixed) |
| Size | +5 adapters ≈ 0.17B → about **5.14B** in total (5.59B if the full Qwen checkpoint is counted), under 6B either way |
| Speed | six readings in one batch: about +2-3 s per request on a T4, about +1 s on the A30 (today 8.4-9.2 s mean on a T4, slowest ~41 s) |
| GPU | Stage 0 ~1.2 h; Stage 2 one 12 h session for validation (+ one for all data); Stage 3 ~4 h |

## 5. Steps and decision rules (rules fixed before any run)

### Stage 0: how much is perfect hearing worth? (about 1.2 GPU-hours, main)

Run 0012 on the 386 validation requests with the correct text instead of the heard text, in two versions:
- (a) every turn correct;
- (b) only the latest request correct.

This gives the real hearing pool, which requests flip, and how much earlier turns matter. main holds 0012's files and
has 10.3 h until the reset.

**Rule:** go on to Stage 2 only if (a) scores at least 5 points above 71.57. Otherwise hearing is not the
bottleneck, and the view's realistic share would be too small to see.

### Stage 1: build (no GPU, on this machine)

1. **The view builder.**
   - It aligns the five readings to the main text and keeps meaningful disagreements only.
   - It caps alternatives: at most 6 spans per clip, 4 words per alternative.
   - Rule built into tests: if all five readings equal the main text, the view equals today's text exactly.
2. **Training input.** The training data reads the view instead of the single transcript.
3. **Synthetic conversations.** The 564 template conversations for unseen apps have no real readings, so their views
   are simulated from the existing noise model. The simulation uses the real rates: 16 % of words disputed, and the
   right word offered in about half of the misheard cases.
4. **Inference.**
   - Six readings per clip, as one batch.
   - The package path (solve) builds the view.
   - The five adapters are exported unmerged next to the averaged one.
5. **Offline checks** on rendered examples, and the prompt-length check.

### Stage 3: hard-example speech training (your idea; about 4 GPU-hours on acc3, before the reset)

It targets the words no reading hears (4.5 points at stake, mostly common words):
- continue training each of the five speech adapters for one round;
- weight the loss on key-word tokens ×3 (numbers, time words, words that become call arguments);
- repeat ×2 the clips whose key words were misheard in the held-out readings.

Per fold, the weights and repeats come only from that fold's training clips, so the measurement stays honest. acc3
already holds all fifteen fold adapters, so no large upload is needed.

**Rule (speech measures, as for earlier speech changes):**
- on latest requests, key terms right goes up by at least 2 points;
- word errors are not worse (their interval does not sit above 0);
- earlier turns get no worse by more than 0.3 points.

If it passes, Stage 2 uses the new readings. If not, Stage 2 uses today's. Run it before Stage 2 so the agent trains
on the best readings.

### Stage 2: agent retraining with the view (started 10 Nov 23:24 GMT+7 on acc6)

Two runs in parallel (both on acc6, which allows two at once), so no waiting is added:
- **(a) validation run:** the current best recipe plus the view, same seeds, 386 validation requests;
- **(b) all-data run:** the all-data recipe plus the view, ready to submit.

The base recipe includes the pairs if the public result of tonight's pairs run convinces you.

**Rule for (a):**
- mean ≥ current best + 1.0;
- neither half (random, unseen apps) lower by more than 1.0;
- no more broken calls;
- time per request within the limit.

The side measure (key words broken and fixed by restating) is reported next to it. If (a) keeps, (b) is the
submission candidate, and its public score is a second check.

### Stage 4: package (only if Stage 2 keeps)

Rebuild the Docker package with the base speech model and the five adapters (`export_models.py
--asr-view-adapters`; `solve.py --view-adapters`). Then run all 634 public requests through it, to check the 30 s
limit with margin before any upload. The speech step is measured on its own first (`lifemate/view_bench.py`).

## 6. What this plan does not do, and why

- **Context hints to the speech model:** tried 5 Nov. The transcripts got better, the score did not.
- **Synthetic voices:** tried 5 Nov, no change.
- **PhoWhisper-large:** small gain (8.1 vs 8.8 %), and it may break the 6B limit depending on how it is counted.
- **More epochs or more copies of the same speech training:** tried. The averaging already captures most of what
  copies give.
- **A plain majority vote of the five readings:** a vote keeps the majority. Today's numbers show the minority
  reading is often the right one, and only the agent, with context, can tell.
- **Training on public-test audio:** not allowed (no labelling of public test).

## 7. Risks and how each is checked

- **Training/test mismatch.** Training views come from fold models trained on two thirds of the data. At test time
  the five full models agree more often, so fewer braces appear. This is the same kind of mismatch as today's single
  transcript. The validation run uses held-out readings, so it measures the realistic case.
- **The agent over-trusts an alternative.** The side measure (broken vs fixed) catches it, and so does the score
  rule.
- **Speed.** Six readings of the latest request, one of every earlier turn. The first design (unmerged adapters) was
  19 times slower than today; the second merges one adapter at a time. Stage 4 checks the full public run on a T4
  against the A30 limit with margin.
- **Size rule.** The rules do not say how parameters are counted. The plan stays under 6B under both readings.
- **One change at a time.** Stage 2 adds only the view to the best recipe of the day. Stage 3's speech change is
  judged on its own speech measures first.

## 8. Rules check

- Only our own fine-tuned adapters of the allowed PhoWhisper-medium, and no outside services at inference.
- No labelling of public-test data.
- The 6B parameter limit holds (5.14B or 5.59B).
- Time per request will be checked in Stage 4.

---

## Appendix: how the numbers were measured

Scripts are in `scripts/hearing_analysis/`, copied from this session's scratchpad. Run them with
`LIFEMATE_DATA=$PWD/train+public_test/train+public_test python3 scripts/hearing_analysis/<script>.py`.

| Script | What it measures |
|---|---|
| `keyword_pool.py` | sections 1 and 3.3: requests grouped by the restated request against what was said (0012, `outputs/notes-aux/aux_eval`); key words typed and marked common/rare by their frequency in training texts outside validation |
| `restate_effect.py` | section 3.2 (validation): key words fixed and broken by restating |
| `readings_split.py` | section 3.3 table (validation) and the restating counts on the probe runs |
| `grounding.py` | section 3.2 (probe runs): where each fix came from, how many breaks all five readings had right, and what the words no reading hears look like |
| `agreement.py` | section 3.1: word accuracy where the readings agree and where they disagree |
| `readings_view.py` | section 4: how many clips show alternatives, view length, and how often a misheard key word is offered |
| `examples.py` | the example views in section 4 |

Data used:
- Readings: `outputs/exp7/asr_medium/medium_train.json`, `outputs/w1-asr/asr_m10/medium10_train.json`,
  `outputs/b-synth/b/b_train.json`, `outputs/asr-s2027/s2027_train.json`, `outputs/asr-s2028/s2028_train.json`, and
  the averaged `outputs/asr-avg5/avg5_train.json`. All are held-out readings on the same folds.
- Restated requests: `outputs/notes-aux/aux_eval` (validation) and `outputs/probe-fold*/probe_f*/probe.0.jsonl`
  (training samples).
- Text normalisation: `asr_eval.normal_tokens`, with numbers spelled out and fillers dropped.

Two limits of these measurements:
- "Key word" is a word-level proxy. It misses words that matter only through choosing an item from a list.
- "Points at stake" credits a whole failed request to its first hearing error.
- Stage 0 replaces both with a direct measurement.
