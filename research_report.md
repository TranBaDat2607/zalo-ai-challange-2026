# LifeMate research report: what the data says, and how to turn it into points

Written 7 Nov 2026 (times GMT+7). It goes with `eda.md`, which has every table and the scripts that reproduce them.
Starting point: the five-copy averaged speech model plus the two-copy averaged Qwen3.5-4B adapter. It scores 66.71 on
the 386-sample validation set and 66.68 on the public board (final1). The Docker solution is due 16 Nov 23:59, so 9
days are left.

## In short

1. **The data comes from three generator batches, A, B and C,** each with its own dates, cities, people, apps,
   conversation style and labelling habits. Train and public test show the same three batches, in the same order. Public
   is 24 % A, 32 % B and 44 % C, and the private test will very likely look the same. The batch can be read from the
   visible inputs (94 % agreement on public).
2. **Batch C is where the score is lost, and the language model loses it, not the speech model.** On samples whose
   transcript is word-perfect, batch A scores 92.6, batch B 88.1 and batch C only 62.6. Inside batch C, transcript
   errors barely matter (62.6 with a perfect transcript, 54.7 with three or more wrong words).
3. **The scorer's state check ignores free text.** Names, titles, message bodies and places are removed before the
   state is compared. What sets a sample to 0 is a wrong number, time, duration, amount, ID, count or creation order.
   Batch C's failures are exactly those: arithmetic on times, "do it N times", and pointing back at earlier turns.
4. **My recommendation is one bet for the remaining days: teach the language model to write a short worked note before
   its calls.** The note spells out the time and duration arithmetic, the count, and which earlier item "that one" refers
   to. Large models write these notes for the training samples during development, which the rules allow. The bet runs
   on acc2 or acc3, next to the four-copy final, which stays the fallback. If it works I expect +1 to +2.5 points. It
   could also give nothing, so the keep-or-drop rule below is fixed now, and the decision comes on 9 Nov.
5. **One small, safe step is available now:** two post-processing rules that follow batch habits. They add +0.35 on
   validation and cannot change the saved state.
6. **Several things look tempting but do not pay:** more speech work, punctuation rules, a bias toward more read calls,
   rewriting contact names, and longer training prompts. The evidence is in section 9.

## 1. The plan, ranked

| # | What | Expected gain on the test | Time and GPU cost | Can validation or the board show it? | Risk |
|---|---|---|---|---|---|
| 1 | Worked notes before the calls, aimed at batch C (section 3) | +1 to +2.5 (estimate; could be 0) | about 1.5 days of work; one 8-hour Kaggle session for the check (two copies, one per GPU), one 10-hour session for the final copies | Partly. A +2 gain is at the edge of validation's noise (a paired 95 % interval of about ±2.7); the batch C slice (192 samples) carries most of the signal | Longer outputs: about +2 to 4 s per sample on an A30. The Docker rehearsal must be redone |
| 2 | Batch-habit rules in post-processing (section 5) | +0.1 to +0.4 | 2 hours, no GPU | No: 3 validation samples, perhaps 5 public | Cannot change the saved state. A misread batch costs at most one call's match |
| 3 | Report every result per batch and reweighted to 24/32/44 (section 2) | none directly; fewer wrong decisions | minutes | n/a | none |
| 4 | Stop the items in section 9 | saves days | none | n/a | none |

Section 6 covers the private-round risks: new apps, the batch mix, the time limit, and the label-noise floor.

## 2. Discovery: three batches, visible from the inputs

**Evidence** (eda.md section 2). Sorting samples by id shows sudden switches in date, city and the pool of user
personas. Public test switches at ids 174 and 393, train at 425 and about 917.

| | A | B | C |
|---|---|---|---|
| share of train / validation / public | 26 / 15 / 24 % | 28 / 35 / 32 % | 46 / 50 / 44 % |
| date, city | November; 3 cities | September-October; Hà Nội | October-December; 5+ cities |
| apps installed, earlier user turns, gold calls (means) | 12.3, 2.3, 3.2 | 7.7, 0.8, 1.9 | 8.4, 3.1, 2.0 |
| style | several requests in one, conditions, self-corrections | one clear request, Northern speech | follow-ups to earlier turns, regional speech, small talk |
| speech-model word errors | 3.5 % | 8.5 % | 8.2 % |
| validation score now | 79.5 | 73.0 | 58.4 |
| public samples with an app train never had | 0 % | 77 % | 92 % |

A logistic regression on visible inputs (date, city, number and kind of apps, history length, request words; no
persona names) finds the batch with 96 % accuracy on train (5-fold). On public it agrees with the date/city switch on
94 % of samples, and on 96 % of the 88 % where it is confident. Every public batch B sample is recognised
(`scripts/eda/batch_detect.py`).

**Why it matters.**
- Batch C is 44-46 % of every split, so any change has to be judged mainly by what it does to batch C.
- Validation under-weights batch A (15 % against 24 % on public), because the held-out-app half only draws from B and
  C. Reweighted to the public mix, validation predicts 68.15, against 66.68 measured on public. The two agree within
  the board's own noise (about ±1.7 points for one score), so validation is a fair guide once it is read per batch.
- Some answer-key habits change between batches (section 5). One model trained on all three learns an average habit.

**What to do.** From now on, report every validation run by batch and reweighted to 24/32/44 (`batch_table.py` prints
both). Keep the paired comparisons on the same samples. Do not use sample ids in the solution: the position pattern is
an artefact of how the files were numbered. The inputs carry the same information more safely.

## 3. Discovery: batch C is lost by reasoning, not hearing (the main lever)

**Evidence.**
- Validation score by the number of wrong words in the final transcript:

  | | A | B | C |
  |---|---|---|---|
  | word-perfect transcript | 92.6 (27 samples) | 88.1 (41) | **62.6** (37) |
  | 1-2 words wrong | 82.6 | 79.7 | 60.4 |
  | 3 or more wrong | 32.3 | 43.0 | 54.7 |

  In A and B, hearing decides the score. In C the score is low even when hearing is perfect.
- Batches B and C have almost the same word error rate (8.5 % and 8.2 %), but C scores 15 points lower.
- Inside C, the follow-up requests (train 1095-1533) score 59.2. The long small-talk histories that end in a new
  request (train 1643-1753, public 649-699) score 53.2, and 43 % of them end in a wrong state.
- What goes wrong on word-perfect batch C transcripts:
  - arithmetic on times and durations ("từ chín giờ tới mười giờ kém mười lăm" logged as 65 minutes instead of 45);
  - "do it N times" done once, or the other way round;
  - "ổng", "bữa đó", "cái đó" resolved to the wrong earlier item;
  - an explicit choice ignored (pay by e-wallet);
  - a Southern or Central word leading to the wrong tool.
- Replaying our calls and gold's and comparing the states shows what breaks the 91 wrong-state samples:
  - an item created or deleted wrongly: 45;
  - a wrong value: balance 10, progress minutes 10, status 8, time 7, minutes 6, start or end 9.

  These are mostly computed values, not misheard words.

**Why it matters.** Raising batch C by 5 points adds about 2.2 to the total. Speech gains barely reach batch C, because
its errors happen after the words are already right.

**What to do: worked notes before the calls (distilled reasoning).**
- *Notes.* For each of the 1,545 train samples, a large model writes a short note of at most about 60 words that leads
  to the gold calls. The rules allow this: "Synthetic data may be generated with other services or models (LLM, TTS,
  ...) during development, but these must not be used at inference."
  - The note's input is the visible conversation plus the gold calls. Its content is the resolved dates and times with
    the arithmetic shown, counts, the earlier turn or item being referred to, the chosen tool and its reason (from
    the tool's description), and the missing value when the answer is an ask.
  - A script checks every note: each number, time and ID in the gold arguments must appear in it, and no number in it
    may contradict gold. Notes that fail are written again or dropped.
- *Format.* With `--denoise`, the agent already opens a thinking block before its first call and restates the request
  there. The note goes right after that restatement, on the first step of the final turn only. Later steps stay as they
  are, so run time grows by one short paragraph per sample.
- *Training.* The current E1 recipe (exp7 transcripts, name masking, 2 epochs), with notes as extra target text. Two
  fold-split copies with the two current seeds, one per GPU in a single Kaggle session, averaged like the current pair.
  The comparison is then pair against pair on the same five-copy transcripts.
- *Rule fixed before any result.* Keep the notes if all of these hold; otherwise ship the four-copy final unchanged:
  - the validation mean is above 66.71;
  - neither the random half nor the held-out-app half is worse;
  - batch C is up;
  - time per sample stays under the 30 s limit at A30 speed, measured the same way as in earlier runs, and the mean
    rises by no more than half.
- *Schedule.*

  | Date (GMT+7) | Step |
  |---|---|
  | 7 Nov | Note generator and checker; notes for all train samples |
  | 8 Nov | Two fold copies in one session (about 8 h, one per GPU), then the validation run (about 40 min) |
  | 9 Nov morning | Decision |
  | 9-11 Nov, if kept | Two all-data copies with notes in one session (about 10 h) |
  | 12-13 Nov | Export, offline Docker rehearsal, one public upload as a check |
  | 14-15 Nov | Freeze |

- *Cost and risk.*
  - About 1.5 days of work and about 19 session-hours of Kaggle GPU (8 + 1 + 10), on acc2 or acc3, which are
    otherwise idle this week.
  - Decoding about 60-100 more tokens should add 2-4 s per sample on an A30. The slowest validation sample today
    took 40.8 s on a T4, roughly 15-20 s on an A30.
  - Small models sometimes get worse with noisy notes; the checker and the fixed rule are the guard.
  - The main cost is attention in the last week. If the 9 Nov decision is negative, nothing else changes.

## 4. Discovery: the score depends on structured values, not wording

**Evidence** (eda.md section 5, from the organisers' `zaic_tools` source).
- How the state check works:
  - it drops every field named address, body, content, dropoff, label, location, name, note, pickup, subject, text
    or title, and the information-only apps (weather, gold price, fuel price);
  - it lower-cases text, and compares lists of plain values as sets;
  - lists of objects keep their order, and new items take IDs from a counter. Creating two reminders in the other
    order is a wrong state.
- Defaults are invisible to the state: a calendar end of start + 1 h, repeat "once", priority "normal".
- Validation budget: wrong state on 91 samples (23.6 points lost); right state but some calls wrong on 66 (9.5 points);
  a perfect free-text match everywhere would add only 3.7 points.

**Why it matters.** Wording of messages and titles is not where the score is. Numbers, times, durations, amounts,
choices from fixed lists, which items get created, and in what order: those decide it.

**What to do.** The worked notes (section 3) target exactly these values. Leave message and title wording alone: a
rule matching gold's trailing punctuation changes no validation sample.

## 5. Discovery: the answer key's habits, and the two the model misses

**Evidence** (eda.md sections 3 and 6). Most habits are firm, and the model already follows them:
- **Asks.** An ask names exactly one parameter and is the last call (217 of 217 in gold). All 37 of our validation asks
  do the same.
- **Contact searches.** A contact search uses the contact's exact stored name: 204 of 204, and 112 of 112 where the
  contact is then used. Rewriting our searches to the stored name changes one validation sample (+0.09), so the model
  already does this.
- **Calendar listings in batch A.** These never carry date filters (71 of 71), and ours have none either (13 of 13).

Some habits switch with the batch:
- with no spoken duration, batch B writes a calendar end of start + 1 h (23 of 24); batch C leaves it out (11 of 11);
- batch B gives home-automation rules a title (16 of 16); batch C never does (0 of 4);
- `phone.call` by number in B (14 of 19), by contact in C (8 of 13); dates on calendar listings mostly in C;
  `near` on place searches and `delay_minutes` on appliances only in C.

**Why it matters.** The first two batch habits cannot change the saved state:
- an explicit one-hour end equals the default;
- a rule's title is free text, which the state check drops.

So they can be applied after the model as rules, with no risk to the state. The other batch habits change what is
called or stored, and are best left to the model.

**What to do.** Add both rules to post-processing, driven by the batch classifier from section 2. Apply a rule only when
the classifier's probability is at least 0.9; otherwise leave the call as the model wrote it.
- *Measured:* +0.35 on validation (3 samples changed, all up, none down: `post_rules.py`).
- *Expected on the test:* +0.1 to +0.4.
- *Cost:* 2 hours (export the classifier's weights as a small JSON file; no new library in the image).
- *Can it be seen?* Not on validation or public. It rests instead on 54 consistent train examples (34 calendar events,
  20 rules) and one exception.
- *Limit:* the rule's evidence includes the validation samples themselves, so +0.35 is an upper estimate.

## 6. Discovery: new apps cost 5 to 10 points per affected sample

**Evidence.**
- Comparing the held-out-app half with the random half *within the same batch* removes the batch mix from the
  comparison: B scores 69.3 against 79.1 (−9.8), C 56.0 against 60.9 (−4.9).
- Public B and C carry an app train never had in 77 % and 92 % of samples (21.9 % of their installed apps).
- On samples whose state is right, our read-call mistakes are mostly on held-out apps:
  - `fitness.get_activity` repeated 11 times;
  - wrong `library.search` queries.

**Why it matters.** The private test will very likely bring new apps again, in B and C. If they are the same 11 apps as
public, the model's practice conversations for those apps help. If they are different, only general skill helps, and
the held-out-app half is the better predictor of the private score.

**What to do.**
- Keep tool-name masking.
- Let the worked notes quote the tool description when choosing a tool for an unfamiliar app.
- Keep judging every change on the held-out half as well, as the decision rules already do.
- Do not read the public score as a promise for private.

## 7. Discovery: the audio is the same everywhere, so speech is not the next lever

**Evidence** (eda.md sections 7-8).
- Same format, same evened-out loudness, the same spectrum band by band, and the same dialect mix in train and public.
- Word errors are 7.18 % overall: Northern speech 6.2 %, Southern 10.2 %, Central 7.9 %; noisy clips (under 20 dB)
  9.6 % against 5.9 % for clean ones.
- The remaining errors are a long tail of sound-alike words. Past predictions of score from word fixes overestimated:
  +1.35 predicted, −0.10 measured, in the 6 Nov harm check.

**Why it matters.** There is no recording shift to adapt to, and the five-copy average already took the cheap gain.

**What to do.** Nothing more before the deadline. With unlimited time, the only targeted step left would be extra
weight on Southern and Central clips.

## 8. Things to watch in the private round

- **Batch mix.** If private matches public (24/32/44), the reweighted validation estimate is the best forecast,
  68.15 now.
- **The 30-second limit.** Keep the budget guard, especially if the notes are adopted. Public long-history samples
  (ids 649-699, 10 earlier user turns) are the slowest.
- **Label-noise floor.** Some gold answers cannot be predicted from the inputs:
  - "if it rains, move the event, otherwise nothing" is an empty answer in 4 cases and "check the weather" in 3,
    with the same wording;
  - flights use airport codes in B but city names in C;
  - a contact search with or without a name depends on the batch.

  This costs about 1-2 % of samples. Do not chase them.
- **Empty answers.** Public batch B has fewer "do nothing" answers from us than train's rate predicts (12 against about
  19); batch C matches (23 against about 21). Either public B really has fewer such requests, since its new apps cover
  more of them, or we act where gold does nothing. Without labels this cannot be checked, so no action.
- **Validation noise.** One validation score has a 95 % interval of about ±4.5 points; one public score about ±3.4.
  Only paired comparisons on the same samples can separate changes of 1-2 points.

## 9. Ideas checked and not worth doing now

| Idea | Result | Source |
|---|---|---|
| Strip or add trailing punctuation to match gold's habit | +0.00 on validation; the model already matches each field's habit | `punct_rule.py` |
| Rewrite contact searches to the exact stored name | +0.09 (1 sample); the model already does it | `post_rules.py` |
| Bias the model toward more read calls | Contradicted. On right-state samples there are 27 extra reads and 29 wrong-argument reads, against 10 missing | eda.md section 11 |
| Batch A calendar listings without dates | +0.00; already 13 of 13 | this report |
| Raise the 3,700-token training cap | 22 longer validation prompts score the same as the rest (65.9 against 66.8) | eda.md section 11 |
| Adapt to a recording shift between splits | There is none | `audio_feats.py` |
| Retry empty contact searches without the name | Tested twice in Wave 1 (+0.34, then +0.08; random half down), already dropped. With the name rewrite it would score a little better, but not enough to repeat the test | log.md |
| Fix the format of asks | Already perfect (37 of 37) | `post_rules.py` |
| Use sample-id positions to find the batch | Works, but fragile and close to a leak; the inputs give 94 % agreement | `batch_detect.py` |

## 10. How the numbers were made

Everything runs on the local CPU in a few minutes. No GPU was used, and nothing under `public_test_environment/` was
read. Train states were read for analysis only.

| Script | What it gives |
|---|---|
| `scripts/eda/batch_table.py <run> <oof.json> <public.json>` | per-batch tables for train, validation and public; the reweighted estimate; gold habits by batch |
| `scripts/eda/batch_detect.py <public.json>` | batch classifier from inputs (scikit-learn; run with the kaggle-grandmaster environment) |
| `scripts/eda/post_rules.py <run>` | the state-safe rules, replayed to prove the state does not move; asks shape |
| `scripts/eda/lost_points.py`, `hash_diff.py`, `errors.py` | where validation points go; what breaks the state |
| `scripts/eda/asr_slices.py`, `audio_feats.py` | speech errors by batch, dialect and audio quality |

Runs used:
- `<run>` = `outputs/harm-check5/avg5_eval` (validation, 66.71);
- `<oof.json>` = `outputs/asr-avg5/avg5_train.json` (out-of-fold transcripts);
- `<public.json>` = `outputs/final1/avg5_asr/public_test.json`;
- public predictions: `outputs/final1/public_avg5asr/submission.jsonl`.
