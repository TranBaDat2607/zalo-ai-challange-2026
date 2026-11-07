# LifeMate: exploratory data analysis

Written 6-7 Nov 2026. Data package v3.2.0 (train 1,545 samples, public test 634). All numbers below come from the scripts
in `scripts/eda/` (section 12); the figures are in `figures/eda/`. "Validation" means the 386-sample holdout (`src/lifemate/splits.json`) scored with the
current best pipeline, `outputs/harm-check5/avg5_eval`: the averaged two-seed LLM plus the five-copy speech model,
66.71 on validation and 66.68 on the public board.

Only train `state.json` files were read, for analysis. Nothing under `public_test_environment/` was opened. Public test
was studied through its inputs (`public_test.jsonl`, the catalog, the audio) and through our own model outputs.

## Summary in plain words

1. **The data was made in three batches, A, B and C, in the same order in train and in public test.** Each batch has
   its own dates, cities, apps, conversation style and labelling habits. The private test will almost certainly follow
   the same recipe: about 24 % A, 32 % B and 44 % C.
2. **Batch C is where the points are lost, and it is the language model that loses them, not the speech model.** With a
   perfect transcript, batch A scores 92.6 and batch B 88.1, but batch C only 62.6. Batch C is 44 % of public test
   and 46 % of train.
3. **The scorer's state check ignores free text.** Names, titles, message bodies, notes, addresses and places are
   removed before the state is hashed, and text is lower-cased. What breaks the hash is IDs, numbers, times, amounts,
   choices from fixed lists, and the order in which new items are created.
4. **The answer key has firm habits.** A contact search always uses the contact's exact stored name (204 of 204). An
   "ask" names exactly one missing parameter and is always the last call (217 of 217). A contact search that finds
   two or more people leads to an ask in 66 of 73 cases. Some habits change between batches: when no duration is
   spoken, a new calendar event gets an explicit one-hour end in batch B (23 of 24) but none in batch C (11 of 11).
5. **The audio is clean and the same in both splits:** 16 kHz mono, levels evened out, the same spectrum, no clipping.
   Southern and Central speech is harder than Northern (10.2 % and 7.9 % word errors against 6.2 %). The dialect mix of
   public test matches train.
6. **The public apps are a real change, but only in batches B and C.** Public batch A uses only the core apps that
   train also has. In public B and C, 77 % and 92 % of samples have at least one app that train never had.

## 1. What a sample is

| | train | public test |
|---|---|---|
| samples | 1,545 (ids 1 to 1753, 208 missing) | 634 (ids 2 to 699, 65 missing) |
| audio clips (final turn + earlier user turns) | 5,036 clips, 6.83 h | 1,933 clips, 2.76 h |
| samples with no history | 527 (34 %) | 215 (34 %) |
| earlier user turns per sample | 0 to 12 | 0 to 12 |
| installed apps per sample | 3 to 18 | 3 to 17 |
| labels | `audio_text`, gold `tool_calls`, `tool_results`, `final_state` | none |

- The missing ids show that both splits were generated with their own numbering and then filtered: 11.9 % of train
  and 9.3 % of public candidates were dropped. The gaps are single ids or short runs (131 single gaps out of 166).
- The final request has 22.5 words on average (median 22, max 67) and lasts 6.9 s (median). History turns are shorter
  (3.5 s median).
- Gold has 2.29 calls per sample (0 to 6): 1,725 writes, 1,599 reads and 217 asks in total. 373 samples change no app
  state, 849 change one app, 323 change two or three.
- Every assistant history turn that called tools carries those calls and their results (2,981 of 3,491 turns). The
  environment already contains their effects.

## 2. How the data was generated: three batches

Ordering the samples by id shows sharp switches in the inputs (date, city, persona pool). They mark three generator
batches. Public test shows the same two switches, at ids 174 and 393.

![Batches along the sample ids](figures/eda/01_batches_along_ids.png)

![Batch shares per split](figures/eda/02_batch_mix.png)

| | Batch A | Batch B | Batch C |
|---|---|---|---|
| train ids | 1 to 424 (397 samples, 26 %) | 425 to 915 (432, 28 %) | 919 to 1753 (716, 46 %) |
| public ids (same input switch) | 2 to 173 (155, 24 %) | 174 to 392 (200, 32 %) | 393 to 699 (279, 44 %) |
| current date | November 2026 | September or October 2026 | October to December 2026 |
| user's city | Hà Nội, TP.HCM, Đà Nẵng | Hà Nội (428 of 432) | 5+ cities incl. Cần Thơ, Huế |
| user personas | 5 in train, 25 in public | 5 in train, 14 in public | 18 in train, 21 in public |
| installed apps (mean) | 12.3 | 7.7 | 8.4 |
| earlier user turns (mean) | 2.27 | 0.79 | 3.14 |
| gold calls (mean) | 3.20 | 1.89 | 2.03 |
| apps used | 19 core apps only (calendar, banking, smart_home, ...) | the long tail, one or two apps per request | the long tail plus follow-ups |
| style | multi-intent, conditional ("nếu mai mưa thì ..."), corrections | single requests in Northern speech | follow-ups that point back into history ("ổng", "bữa đó"), regional speech, small talk |
| answer types: act / ask / read only / nothing | 73 % / 21 % / 2 % / 4 % | 79 % / 5 % / 6 % / 9 % | 64 % / 16 % / 12 % / 8 % |
| speech-model word errors (train, out of fold) | 3.5 % | 8.5 % | 8.2 % |
| validation score (avg5_eval) | 79.5 (n=59) | 73.0 (n=135) | 58.4 (n=192) |
| public samples with an app train lacks | 0 % | 77 % | 92 % |

![Batch profile](figures/eda/03_batch_profile.png)

![Answer types by batch](figures/eda/04_answer_types.png)

Batch C itself has sub-styles along its id range. Requests that follow up on history come first (train 1095 to 1533),
then mid-length histories of 5.5 user turns (1533 to 1643), then long small-talk histories of about 10 user turns that
end in a fresh request (1643 to 1753). Public test ends the same way: public 649 to 699 have exactly 10 user turns of
history, like train 1643 to 1753.

![Validation score by conversation style](figures/eda/11_styles_along_ids.png)

**The batch can be read from the visible inputs.** A logistic regression on the date, city, number and kind of
installed apps, history length and the words of the request (no persona names, since public brings new ones) predicts
the train batch with 96.2 % accuracy in 5-fold cross-validation (95.9 % from metadata alone). On public it agrees with
the date/city switch on 94 % of samples, and on 96 % of the 88 % where it is confident (probability 0.9 or more). Every
public batch B sample is recognised; the errors are batch C samples that look like B or A. A hand rule (September or
October in Hà Nội → B; November with ten or more core apps → A; otherwise C) is right on 87 % of train and 91 % of
public. So the model can learn batch-specific habits in principle, and a rule can be told which batch it is in.

The labelling habits switch a little before the inputs do in train: the last calendar event with an explicit one-hour
end is train_0885, and train_0896, which still has batch B inputs, has none.

## 3. What the answers look like

### Outcome types

| answer | train | share |
|---|---|---|
| act (at least one write) | 1,093 | 70.7 % |
| ask (`sys.ask_missing_info`), after reads | 157 | 10.2 % |
| ask with no other call | 60 | 3.9 % |
| reads only (questions such as "how much is gold today") | 124 | 8.0 % |
| nothing (`[]`) | 111 | 7.2 % |

### Asking for missing information (217 asks)

- Every ask names **exactly one parameter** (217 of 217) and is **always the last call** (217 of 217).
- The parameter is `required` in 139 cases, part of an `x-one-of` group in 75, optional in 3.
- 131 of the 217 ask for an ID (`contact_id`, `chat_id`, `appliance_id`, ...). These are "which one did you mean"
  asks, not "you did not say a value" asks.
- Most common: `phone.call` contact_id (43), `sms.send` contact_id (27), `ewallet.transfer` amount (19),
  `reminders.create` time (7), `video_meeting.create` start (6).
- When a contact search returns two or more people, gold asks in 66 of 73 cases. In train these are mostly two
  contacts with the same name ("Minh" and "Minh"). In the other 6, exactly one hit had the exact name and gold took it.

### Answering with nothing (111 samples)

| reason (keyword heuristic) | samples |
|---|---|
| no installed app can do it ("đặt phòng khách sạn", "gọi xe" with no ride app) | about 82 |
| the user takes the request back ("à thôi khỏi", "cứ để đó") | 22 |
| small talk or thanks | 7 |

27 requests that contain take-back words still have an action in gold, because only part of the request was
withdrawn ("quạt thì thôi đừng bật"). The rule is "do what is left", not "any thôi means nothing".

### Reads

Gold reads what it needs and does not re-read what history already shows. Read tools with optional filters are
mostly called with no arguments: `bill_payment.list_bills` 112 of 112, `smart_home.get_status` 93 of 107,
`calendar.list_events` 87 of 105, `contacts.search` with no query 30 of 234.

## 4. Apps and tools

- Train has 46 apps (147 tools), public 36 apps (122 tools). They share 25 apps (88 tools), and **every shared tool is
  identical** in both catalogs: name, description, parameters and enum values.
- Public-only apps (11): ecommerce, event_tickets, grocery, habit_tracker, pantry, parking, public_transit, recipes,
  stocks, train_bus_tickets, translator.
- Train-only apps (21): appliances, bike_rental, calculator, door_lock, exchange_rate, fitness, home_automation,
  home_energy, home_security, household_chores, learning, library, lottery, loyalty, medication, news,
  package_tracking, podcast_radio, robot_vacuum, subscriptions, video_meeting.
- Public's tool library adds two helper modules train does not have. `_shop_match.py` gives the shopping and food apps
  tolerant search: whole-query substring first, then "at least half of the meaningful words", with filler words such
  as "tìm", "mua", "cho tôi" ignored. `_geo.py` adds place handling.
- Batch A uses only the 19 core apps, in both splits. New apps appear only in batches B and C. There, 21.9 % of all
  installed apps in public are new ones.
- Every installed app exposes its full catalog tool list (no sample hides tools). Only `contacts.get` is never used in
  train gold.

## 5. How scoring really works (from the `zaic_tools` source)

The organisers score by replaying the submitted calls with the same library, so the source is the ground truth.

**The state hash** (`zaic_tools/utils.py`, `canon` and `state_hash`):

- It drops `_meta`, the information-only apps (`weather`, `gold_price`, `fuel_price` in public; train also
  `exchange_rate` and `lottery`), and **every field named** `address`, `body`, `content`, `dropoff`, `label`,
  `location`, `name`, `note`, `pickup`, `subject`, `text` or `title`, at any depth.
- Strings are lower-cased, spaces collapsed, and "700 cm" equals "700cm".
- A list of plain values is compared as a sorted set, so the order of email recipients does not matter for the hash.
- **A list of objects keeps its order.** New items get IDs from a counter (`rem_01`, `rem_02`, ...), so creating two
  reminders in the opposite order gives different IDs and a different hash. 79 train samples (5 %) create two or
  more items with the same tool.
- Consequence: a misheard title, message or place name does not break the state. It only loses that one call's match
  if token-F1 drops to 0.6 or below. A wrong ID, number, time, amount, enum or boolean, an extra or missing write, or
  a swapped creation order sets the whole sample to 0.

**Defaults that make some choices invisible to the hash.** `calendar.create_event` with no `end` stores start + 1 h.
`reminders.create` and `alarm.create` store `repeat: "once"`. `tasks.add` stores `priority: "normal"`. Passing the
default explicitly or leaving it out gives the same state, but it is a different call for matching, because the
argument keys must be the same.

**Rejections.** A call is refused only for a schema error: unknown or uninstalled tool, missing required parameter,
wrong type, enum, range or date format, or no `x-one-of` group present. An unknown ID, a failed search or too little
money is not an error. The call runs, changes nothing and counts as a submitted call.

**Searches.** `contacts.search` matches a lower-cased, accent-free substring on name, relation and phone: "huong"
finds "Hương" and "Hường", but "Cô Mai" does not find "Cô giáo Mai". With no query it returns the whole address book.

**Call matching** (description.md): same tool, same argument keys, non-fuzzy values identical, fuzzy values token-F1 >
0.6 after lower-casing and NFC. Punctuation is not removed, so "nhé." and "nhé" are different tokens.

**Score shape.** For a sample with G gold calls and no other mistake, one missing read gives F1 = 2(G−1)/(2G−1), one
extra read gives 2G/(2G+1). For G = 2 that is 0.67 against 0.80, for G = 3 it is 0.80 against 0.86. A missing read
costs more than an extra one.

## 6. The answer key's habits

### Contact searches

- The query is **always the exact stored name** of a contact in the results (204 of 204), never the relation word.
  The exact string (with capitals) appears in the request text in 166 of 204 cases; ignoring accents and case, 197.
- 30 searches have **no query** (the whole address book). They occur only in batches B and C, mostly before an email
  (`email.create_draft` follows a no-query search 9 times, `email.send` twice), or when the person is described
  rather than named ("chị Dung bên phòng Mua hàng").

![Answer-key habits by batch](figures/eda/08_habits_by_batch.png)

### Optional parameters of writes (share of gold calls that fill them)

| tool | habit |
|---|---|
| `smart_home.light_set` | `power` 93 %, `brightness` 22 % (only when spoken) |
| `ride_hailing.book` | `schedule_time` 77 % (all of batch A), `payment` 2 % |
| `tasks.add` | `due` 85 %, `priority` 3 % |
| `calendar.create_event` | `end` 69 %. With no spoken duration, batch B writes start + 1 h (23 of 24; the exception is train_0896, at the end of batch B) and batch C leaves `end` out (11 of 11). A spoken duration is always written. |
| `calendar.update_event` | `start` and `end` always together (36 of 36) |
| `notes.create` | `title` 94 % (batch B 29 of 29, batch C 1 of 3) |
| `home_automation.create_rule` | `title` in batch B (16 of 16), never in batch C (0 of 4) |
| `reminders.create`, `alarm.create` | `repeat` never filled |
| `sms.send` | `contact_id` 95 %, `phone_number` 5 % |
| `phone.call` | batch B mostly `phone_number` (14 of 19), batch C mostly `contact_id` (8 of 13) |

Other habits that differ by batch: `calendar.list_events` has no dates in batch A (71 of 71) but usually has
`date_from`/`date_to` in batch C (11 of 16; batch B 7 of 18). `maps.search_place` adds `near` only in batch C. `appliances.start_cycle`
adds `delay_minutes` only in batch C.

### Free-text (fuzzy) fields

| field | gold calls | median words | ends with . ! ? | share of words also in the request |
|---|---|---|---|---|
| `reminders.create.content` | 115 | 4 | 0 % | 82 % |
| `sms.send.content` | 79 | 7 | 10 % | 67 % |
| `chat_ott.send_message.content` | 69 | 10 | 61 % | 58 % |
| `calendar.create_event.title` | 39 | 5 | 0 % | 75 % |
| `notes.create.content` | 32 | 12 | 66 % | 41 % |
| `email.create_draft.body` | 24 | 16 | 100 % | 62 % |

Gold text is short and close to the user's words ("nhắn ... là tối nay ăn cơm ở nhà nhé" becomes "tối nay ăn cơm ở
nhà nhé"). Message bodies sometimes rewrite with a greeting ("Chị Hà ơi, ...") or in English to a foreign recipient
("Hi Priya, ..."). Our model already follows the trailing-punctuation habit of every field: a rule that enforces it
changes no validation sample.

### Formats

Date-times always `YYYY-MM-DDTHH:MM:SS+07:00`, dates `YYYY-MM-DD`, money and counts as integers, asked parameters
sorted (trivially, since there is only one).

## 7. Audio

| | train | public |
|---|---|---|
| format | 16 kHz, PCM 16-bit, mono (all clips) | same |
| loudness (95th-percentile frame level) | −19.9 dB median, spread 2.0 dB | −20.0 dB, spread 2.0 dB |
| peak level | 0.40 median, never clipped | 0.40, never clipped |
| leading silence | 0.20 s median | 0.18 s |
| trailing silence | 0.02 s median; 48 % of clips end exactly on speech | same |
| signal-to-noise (frame levels, 95th vs 10th percentile) | 39.8 dB median, 5 % below 14 dB | 38.2 dB |
| recording cut-off frequency | 5 to 8 kHz for 98 % of clips | same |
| clip length | 4.1 s median (final turns 6.9 s), 1.0 to 22.3 s | 4.3 s median, 1.1 to 20.2 s |

- The organisers evened out the levels and trimmed silence, so the speech often runs right up to the end of the file.
- **The two splits are acoustically the same.** Every feature has the same distribution, including the average
  spectrum band by band. There is no recording-condition shift to adapt to.

![Audio features, train against public](figures/eda/10_audio_same_both_splits.png)

## 8. Speech-model errors (five-copy model, out of fold, 5,036 train turns)

| slice | turns | word error rate | turns exactly right |
|---|---|---|---|
| all | 5,036 | 7.18 % | |
| batch A / B / C | 1,298 / 772 / 2,966 | 3.5 % / 8.5 % / 8.2 % | 74.5 % / 35.1 % / 47.1 % |
| final turns / history turns | 1,545 / 3,491 | 7.5 % / 6.9 % | 35.3 % / 59.9 % |
| Northern / Southern / Central marker words | 1,001 / 759 / 378 | 6.2 % / 10.2 % / 7.9 % | 52 % / 33 % / 44 % |
| signal-to-noise below 20 dB / 50 dB and above | 737 / 1,480 | 9.6 % / 5.9 % | 46 % / 60 % |
| clip trimmed at the end / has a silent tail | 3,051 / 1,985 | 7.8 % / 6.3 % | 50.5 % / 55.2 % |

- Dialect is estimated from marker words in the reference text: Southern "nghen", "hông", "tui", "giùm"; Central "mô",
  "ni", "rứa", "răng"; Northern "nhé", "nhỉ", "đấy". Batch C carries most of the regional speech: in its final turns
  38 % are Southern-marked and 11 % Central-marked, against 7 % and 2 % in batch A.
- Batch A's low error rate comes partly from templates. 13 % of batch A train requests have a near-copy elsewhere in
  train (TF-IDF cosine ≥ 0.8), so cross-validation sees almost the same sentence.
- Errors are spread evenly across the sentence (first word 6.8 %, middle 6.3 %, last 6.7 %). The last word is wrong
  more often when the clip was trimmed tight (7.4 % against 5.7 %).
- On our public transcripts the dialect mix equals train's: 35 % Northern, 19 % Southern, 6 % Central markers overall,
  and the same within each batch (public batch C: 36 % Southern, 13 % Central).

![Speech errors by slice and score by dialect](figures/eda/09_speech_errors.png)

## 9. Train versus public test

- **Acoustics:** identical (section 7).
- **Dialect mix:** identical (section 8).
- **Apps:** the change is in batches B and C only (section 4).
- **People and places:** train has 32 user profiles, public 72; 18 are shared, and 294 public samples use a profile
  seen in train. Both splits use the same 5 GPS points (city centres).
- **Assistant history text:** 309 of 1,299 public assistant turns appear word for word in train (canned replies such
  as "Dạ không có gì ạ").
- **Requests:** public batch A is less templated than train batch A. Its nearest train request has median cosine
  0.40, against 0.62 inside train A; near-copies (≥ 0.8) are 3 % against 13 %. Batches B and C have no near-copies in
  either direction.
- **Validation mix:** the holdout has 15 % A, 35 % B and 50 % C, because all held-out-app samples come from B and C;
  public has 24 / 32 / 44. Reweighting the validation batch scores to the public mix predicts 68.15; the all-data
  model scored 66.68 on public (one public score has a standard error of about 1.7 points).

![Unseen apps: score gap and public share](figures/eda/07_unseen_apps.png)

## 10. Label noise and limits

- "If it rains tomorrow then move the event and text X, otherwise nothing", when the forecast says no rain: gold is
  an empty list in 4 cases and "check the weather" in 3 others, with the same wording (batch A). An agent must read
  the weather to know, so the empty ones cannot be scored.
- `flights.search` uses airport codes (HAN, DAD) in batch B and city names ("Đà Nẵng", "Hà Nội") in batch C.
- `contacts.search` without a query versus with one changes by batch for the same kind of request.
- Two train samples need the same call twice (two identical `loyalty.redeem` calls). The agent's stop-on-repeat
  rule blocks this (train_0922 lost its hash that way).

## 11. Where the current model loses points (validation, 66.71)

| bucket | samples | points lost |
|---|---|---|
| wrong final state (hash mismatch, gold not empty) | 91 | 23.6 |
| state right, calls partly wrong | 66 | 9.5 |
| of which: state right but no call matched at all | 16 | 4.1 |
| gold empty, we acted | 1 | 0.3 |

![Where validation points are lost](figures/eda/06_where_points_go.png)

![Score by transcript quality and batch](figures/eda/05_hearing_vs_reasoning.png)

- **By batch and transcript quality** (final turn): batch A 92.6 with an exact transcript, 82.6 with 1 to 2 words
  wrong, 32.3 with 3 or more. Batch B 88.1 / 79.7 / 43.0. **Batch C 62.6 / 60.4 / 54.7.** In batch C, transcripts
  hardly matter: the language model is the limit.
- **By dialect marker:** Northern 67.9, Southern 58.9, Central 41.7 (n = 25), unmarked 73.7.
- **What breaks the hash** (replayed state diff of the 91 failures): an item created or removed wrongly in 45, then
  wrong values in `balance` 10, `progress_minutes` 10, `status` 8, `time` 7, `minutes` 6, `end`/`start` 9. These are
  amounts, durations and times, mostly misheard numbers and wrong arithmetic ("từ chín giờ tới mười giờ kém mười
  lăm" logged as 65 minutes instead of 45).
- **Outcome confusion:** gold acts but we ask 10, gold asks but we act 8, gold acts but we only read 7, gold acts but
  we do nothing 4.
- **Reads:** over all samples, 36 gold reads are missing against 16 extra, but most of them sit in samples whose state
  is wrong anyway. On samples with the right state, read mistakes are wrong arguments (29: `contacts.search` 6,
  `library.search` 4, `fitness.get_activity` 4) and extra reads (27, 11 of them repeated `fitness.get_activity`),
  against only 10 missing. Most are on the held-out apps (fitness, library): a sign of unseen apps, not of a reading
  habit a rule could fix.
- **Free text:** 54 fuzzy values fall to F1 ≤ 0.6. Ours is longer in 30 and shorter in 14. 13 would pass if
  punctuation were ignored. A perfect free-text match would add 3.7 points.
- **Contact searches that find nobody:** 7 samples (1.5 points): "Cô Mai" for "Cô giáo Mai", misheard names
  ("Laura Cota", "Bố Bít").
- **Public, no-call answers:** 38 public samples got `[]`. About 7 of them look like requests a new app could serve
  (parking "kết thúc lượt đỗ", stocks alert, pantry, ecommerce, habit_tracker).
- **Rules that cannot change the state** (`post_rules.py`): rewriting each contact search to the exact stored name of
  the contact used afterwards changes 1 sample (+0.09); applying the batch's calendar-end and rule-title habits, with
  the batch read from the inputs, changes 3 samples (+0.35), none worse; both together +0.43. Our 37 asks all have
  one parameter and come last, like gold, so they need no fix.
- **Prompt length:** only 22 of 386 validation prompts exceed the 3,700-token training cap. They score 65.9 against
  66.8 for the rest, so the cap does not explain the long-history losses.

![Rules tested on validation](figures/eda/12_rules_tested.png)

## 12. Reproducing

All scripts run from the repo root with the `lifemate` environment (the sklearn parts with the `kaggle-grandmaster`
environment).

| script | what it does |
|---|---|
| `scripts/eda/common.py` | loaders; `gen_by_id` and `public_batch` (batch by id, for analysis) and `gen_by_input` |
| `scripts/eda/batch_table.py <run> <oof.json> <public.json>` | every per-batch number in sections 2, 6, 8, 9 and 11 |
| `scripts/eda/batch_detect.py <public.json>` | batch classifier from visible inputs (needs scikit-learn) |
| `scripts/eda/make_figures.py <feats.csv>` | draws the figures in `figures/eda/` (matplotlib) |
| `scripts/eda/post_rules.py <run>` | rules that cannot change the state (contact names, batch conventions), ask shapes |
| `scripts/eda/errors.py <run>` | call-level error taxonomy of a validation run |
| `scripts/eda/lost_points.py <run>` | points lost to hash failures vs partial F1, counterfactuals, scores by family |
| `scripts/eda/hash_diff.py <run>` | replays predicted and gold calls and lists the state fields that differ |
| `scripts/eda/fuzzy_style.py <run>` | gold free-text style, and why ours falls under 0.6 |
| `scripts/eda/punct_rule.py <run>` | tests a trailing-punctuation rule (no gain) |
| `scripts/eda/audio_feats.py <out.csv>` | per-clip audio features for all 6,969 clips (4 s on 10 cores) |
| `scripts/eda/asr_slices.py <oof.json> <feats.csv>` | speech-model errors by batch, dialect, quality and position |

`<run>` is a folder of `detail.*.jsonl`, for example `outputs/harm-check5/avg5_eval`; `<oof.json>` is
`outputs/asr-avg5/avg5_train.json`.
