# Model design and experiments

How the severity model works, its full results, and every experiment tried,
with what each one showed. The overview and headline results are in
[README.md](README.md).

Two separate pipelines answer two questions. They never share a model; they
meet only in the final record for each report:

- **Severity** ("how badly was the patient harmed"): this repository.
- **Event type** ("what kind of event is it"): the separate `11-buckets`
  repository, an 11-way classifier.

## Severity pipeline

```mermaid
flowchart TD
    A["Report\n23 raw columns"] --> B["Keep only submission-time fields:\nevent_comments, Location Name,\nEncounter Service, Age at Encounter,\nmedication fields\n\nBlocked: manager_comments,\nunit_actions_taken, shareable_lessons, ..."]
    B --> C["One string:\nUnit: ... Service: ... Age: ...\n+ narrative"]
    C --> D["TF-IDF\n20,000 words and word pairs"]
    D --> E["Logistic regression on 10 grades\ntrained on 50,091 reports (Jan–Aug),\nbalanced class weights"]
    E --> F{"One probability\nper grade"}
    F -->|"most likely grade"| G["Letter grade"]
    F -->|"sum of E..I"| H["Triage score → review flag"]
    F -->|"sum per group"| I["none / some / serious"]
```

### Example

Input, as the model sees it:

```
Unit: ICU. Service: Cardiology. Age: 74. Prescribed: Warfarin 5mg.
Patient found on floor at 0300, alert and oriented, complaining of
left hip pain. X-ray confirmed fracture. Transferred to OR for repair.
```

Output of the saved word-counting model:
`A:3% B1:5% B2:6% C:15% D:9% E:36% F:18% G:5% H:1% I:1%`, so the letter grade
is **E** and the triage score **61%** (the sum of E through I).

```python
TfidfVectorizer(
    stop_words="english", max_features=20000, ngram_range=(1, 2), min_df=3,
    token_pattern=r"(?u)\b[\w-]+\b",  # keeps hyphenated terms like "X-ray" intact
)
LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
```

The token pattern matters: scikit-learn's default drops single characters,
which turned "X-ray" into "ray" in every explanation.

### Why one 10-grade model

Three designs were built on the same features:

| Design | Trained against | Outcome |
|---|---|---|
| 3 buckets directly (`experiments/baseline_grader.py`) | `none` / `some` / `serious` | Superseded: gives no letter grade |
| **10 grades** (`severity_model.py`) | A, B1, B2, C, D, E, F, G, H, I | **Kept.** The letter grade, the 3-bucket label and the triage score all come from one model |
| Binary (`experiments/ordinal_vs_coarse.py`) | harmed / not harmed | Built only to check that the 10-grade model's triage score is as good as a dedicated model |

Compared with the direct 3-bucket model, the derived buckets have much higher
precision on `some` and `serious` (0.55 → 0.76 and 0.62) and somewhat lower
recall (0.89 → 0.83 and 0.80 → 0.75). Because the priority is sensitivity,
flagging uses the triage score with its own recall-tuned cutoff, not the
bucket label; the bucket is a readable summary.

## Results of the word-counting model (October test month, 8,312 reports)

From `severity_model/evaluation.json`.

| Grade | Precision | Recall | Test reports |
|---|---|---|---|
| A | 0.45 | 0.68 | 442 |
| B1 | 0.15 | 0.34 | 47 |
| B2 | 0.75 | 0.81 | 1,505 |
| C | 0.77 | 0.70 | 2,487 |
| D | 0.89 | 0.81 | 3,428 |
| E | 0.58 | 0.84 | 318 |
| F | 0.65 | 0.86 | 65 |
| G | 0.60 | 0.50 | 6 |
| H | 0.72 | 0.93 | 14 |
| I | — | — | 0 |

| | Model | Always guessing the most common grade |
|---|---|---|
| Exact letter accuracy | 76.6% | 41.2% |
| Mean grade distance | 0.39 | 0.95 |
| Quadratic weighted kappa | 0.72 | 0.00 |

| Bucket (derived) | Precision | Recall | F1 |
|---|---|---|---|
| none | 0.99 | 0.99 | 0.99 |
| some | 0.76 | 0.83 | 0.79 |
| serious | 0.62 | 0.75 | 0.68 |

**Triage**, cutoff set on September for at least 95% recall, then frozen:

| | Value |
|---|---|
| Cutoff (raw triage score) | 0.2361 |
| Recall on September | 95.2% |
| Recall on October | **96.0%** (387 of 403) |
| Specificity on October | 88.0% |
| Precision on October | 28.9% |
| Reports flagged | 16.1% |
| AUPRC / AUROC | 0.871 / 0.986 |
| Sensitivity at 96% specificity | 90.3% |
| Brier score, raw → calibrated | 0.031 → 0.014 |

Pooled over the whole month, "the top 20 reports" means little, so ranking is
measured per day: reading the top 20 reports of each day finds 89.3% of that
day's harmed patients on average; the top 50, 97.1%.

**Subgroups** (`severity_model_extended.py`): recall by service carries the
number of harmed cases and a Wilson 95% interval. Every service's interval
overlaps every other's, so no disparity is established, and subgroup
membership in the synthetic data is generator-assigned.

## The serious tier

### Missed serious cases

Across every recall target tested, the same few October G/H cases are missed:
`SYNPROD-TEST-0006980` (grade H, score 0.208), `SYNPROD-TEST-0009928`
(grade G, 0.152) and, below 95% targets, `SYNPROD-TEST-0001789` (grade G,
0.310). Their narratives describe the moment of discovery in hedged, near-miss
language ("could have received an incorrect dose", "patient looked fine and
was talking normally"). Two explanations fit and the data cannot separate
them:

1. The harm became clear later, to a reviewer who knew the outcome, using
   information the narrative never contained.
2. Label noise: the narratives are synthetic, generated from an archetype and
   a label.

The question to answer with real data is whether real G/H reports ever read
like a caught near miss at intake.

- A cutoff of about 0.152 catches all 20 October serious cases, at a flag rate
  of 28.9% instead of 16.1% (about 25 more false alarms per day). It was
  fitted on the test month, so it is optimistic (Wilson 95% interval on 20/20:
  about 0.84–1.00).
- September cannot be used to tune for these cases: every September G/H/I
  case scores at least 0.350, above any cutoff in use, while October's misses
  score 0.152–0.310. The two months also differ in mix (September: 7 G, 0 H,
  9 I; October: 6 G, 14 H, 0 I).
- A legitimate fix that does not reintroduce leakage is **re-triage on
  update**: manager comments must not be used for the first triage, but once
  they exist, re-scoring the report can raise its priority.

### Rolling evaluation (303 serious cases)

`rolling_evaluation.py` repeats the production split with an expanding
window: train on months up to k−2, set the cutoff on month k−1, test on month
k. Starting from January, that gives 8 folds testing March–October; every
report in those months is scored once by a model that never saw its month.
The last fold is the production split and reproduces the saved cutoff.

| | Count | Rate | Wilson 95% |
|---|---|---|---|
| Flagged by the triage cutoff | 297 / 303 | 98.0% | 95.7–99.1% |
| Labelled `serious` | 157 / 303 | 51.8% | 46.2–57.4% |
| … grade G | 13 / 69 | 18.8% | 11.4–29.6% |
| … grade H | 76 / 112 | 67.9% | 58.7–75.8% |
| … grade I | 68 / 122 | 55.7% | 46.9–64.2% |
| Scored above 95% of the month's unharmed reports | 277 / 303 | 91.4% | 87.7–94.1% |

| Test month | Training reports | Cutoff | Serious flagged | Labelled `serious` |
|---|---|---|---|---|
| Mar | 6,383 | 0.283 | 45/46 | 13/46 (28%) |
| Apr | 12,702 | 0.267 | 47/47 | 18/47 (38%) |
| May | 19,280 | 0.221 | 29/29 | 15/29 (52%) |
| Jun | 25,722 | 0.208 | 37/39 | 25/39 (64%) |
| Jul | 32,006 | 0.249 | 57/58 | 32/58 (55%) |
| Aug | 37,779 | 0.239 | 48/48 | 30/48 (62%) |
| Sep | 43,536 | 0.252 | 16/16 | 9/16 (56%) |
| Oct | 50,091 | 0.236 | 18/20 | 15/20 (75%) |

- This is a development metric: January–August informed every modelling
  choice, and October alone remains the final test.
- Triage flagging is near its ceiling (6 misses in 303), so it cannot tell
  candidate models apart; the `serious` label (146 misses) and the catch rate
  at a 5% false-alarm rate (26 misses) can.
- The `serious` label improves with training data (28% in March, 52–75% in
  the last six folds), so the pooled 51.8% understates the production model.
- **Grade G** is almost always flagged but rarely labelled `serious`: for 29
  of the 55 unlabelled G reports the most likely grade is E. Most state the
  outcome outright ("permanent nerve damage") but describe a routine kind of
  event (infiltrated IV, clotted specimen), and the model grades by the kind
  of event. A "permanent harm" phrase rule was rejected: it matches 1,667
  reports, only 55 of them grade G, mostly through negations ("no permanent
  damage").
- Precision and flag rate are reported per fold only: January–August
  over-samples harm (about 15% of reports versus 4–5% in September and
  October).
- March–August may be slightly easier than a natural month (98.5% versus
  94.4% of serious cases flagged), but with 36 natural-rate cases the
  intervals overlap.

## Fields and leakage

- **Post-review fields** (`manager_comments`, `unit_actions_taken`,
  `shareable_lessons`, `HPI Designation`, `Analyst-Report Type`,
  `Level of Invet`) are excluded. `experiments/leakage_inflation_check.py`
  adds them back to measure the effect: near zero on this synthetic data,
  though manager comments likely carry more signal in real reports.
- **Report Type** (`Analyst-Report Type`) is filled in by an analyst after
  review, so it is circular with the harm label. "Serious Event" agrees with
  harmed (E–I) 99.3% of the time, mostly through grades E and F; most of the
  worst cases (147 of 167 grade I, 127 of 144 H, 71 of 84 G) are filed as
  "Incident". It is not modelled, including as a pre-fill target.
- **Event Type** is filled in by a reviewer after submission, so it is never
  a severity input; predicting it (the `11-buckets` model) fills a real gap.
- **HPI Designation** is modelled as a pre-fill suggestion only
  (`prefill_extra_fields.py`), never as a severity input.
- `data_pipeline.py` drops reports with a `Deleted` harm score and counts
  them, and orders B1 before B2, matching the hospital's own grading code.

## Experiments

### Hand-written examples for grades G, H and I (rejected)

`experiments/augment_rare_grades.py` added 60 hand-written reports (20 per
grade, 15 scenarios) to the training months only. No measurable effect:
accuracy, mean grade distance and kappa moved by noise, and G/H precision and
recall were unchanged. The missed serious cases stayed missed at nearly the
same scores. Of the 268 new words the examples introduced, none appear in one
missed report and one ("critically") in the other: the examples used explicit
outcome language, while the hard cases are hedged. More examples of the
obvious kind cannot teach the quiet kind.

### Adding a predicted event type to severity (rejected, twice)

- On frozen MiniLM embeddings (`experiments/combined_mtl.py`, the
  `11-buckets` architecture): severity macro F1 0.451 ± 0.020 with the
  event-type hint and 0.444 ± 0.005 without (3 seeds each), far below the
  word-counting model's 0.82. The encoder is too weak for this question.
- On fine-tuned DistilBERT (`experiments/combined_finetune.py`): 93.8% of
  harmed patients caught at 96% specificity with or without the hint, and
  event-type accuracy about the same (83.8% vs 83.5%). Both versions caught
  all 20 October serious cases, but 20 cases are too few to rely on.

### Improved word-counting settings

`experiments/improve_sensitivity.py` tried 11 settings, chosen on
June–September only (each month predicted by a model trained on earlier
months), 3,116 harmed patients:

| Setting | Harmed caught at 96% specificity | Serious caught (of 161) |
|---|---|---|
| Current model | 88.7% | 145 |
| Simpler (C=0.25) | 84.5% | 149 |
| Looser (C=4) | 90.5% | 145 |
| Much looser (C=16) | 89.8% | 144 |
| No class weights | 88.9% | 125 |
| Bigger vocabulary | 88.5% | 148 |
| Words + letter chunks | 90.5% | 153 |
| Separate harmed / not-harmed model | 89.2% | 137 |
| Average of current + harmed / not-harmed | 89.6% | 143 |
| **Words + letter chunks, C=4** | **91.3%** | **153** |
| Words + letter chunks, C=16 | 90.6% | 151 |

The winner, checked once on October: 91.6% (369 of 403) versus 90.3%; both
caught 17 of 20 serious cases. In the rolling evaluation
(`python3 -m experiments.rolling_improved`) it flags 11.4% of unharmed
reports instead of 14.2% at the same harm recall (94.9% vs 94.8%), labels
183 serious cases `serious` instead of 157 (McNemar p < 0.001) and 14
non-serious ones instead of 22, but flags 3 fewer serious cases for review
(294 vs 297, p = 0.25). It is not adopted: the default model keeps the
higher serious-case flag count.

### DistilBERT

`experiments/finetune_distilbert.py` fine-tunes DistilBERT, a small neural
language model that reads words in context. At 256 tokens only 2% of reports
are cut off (26.5% at 128; the 95th percentile is about 228 tokens).

| Model (October) | Caught at 96% specificity | Recall at September cutoff | Precision | Reports flagged | Serious missed (of 20) | Bucket macro F1 | Grade accuracy |
|---|---|---|---|---|---|---|---|
| Word-counting model | 90.3% | 96.0% | 28.9% | 16.1% | 2 | 0.82 | 76.6% |
| DistilBERT, 10 grades (first run) | **94.3%** | 94.8% | **43.0%** | 10.7% | 2 | 0.855 | 79.0% |
| DistilBERT, severity + event type | 93.8% | 95.8% | 40.0% | 11.6% | 0 | 0.816 | 79.3% |
| Same, with the event-type hint | 93.8% | 95.5% | 38.1% | 12.2% | 0 | 0.852 | 79.8% |

The first run's recall at the September cutoff (94.8%) fell just short of
95%, and in 5 of 7 earlier rolling folds a 95% September cutoff fell short the
following month. The saved model therefore uses a cutoff set for 96% recall
on September (`experiments/distilbert_retune.py`): on October it flags 95.5%
of harmed patients (385), misses 0 of 20 serious cases, flags 12.1% of
reports with 38.3% precision, and reaches 93.3% at 96% specificity (second
training run). Results: `distilbert_results/`.

### Penn State Health's model on the same data

The hospital's Clinical-Longformer training script (4,096-token input) was
run on the synthetic dataset with this project's month-based split. Changes
were limited to what running it required: dataset and column names, the
split, current library versions, resuming after a disconnect, and one fix
(its class weights give a class with no examples a very large weight; the
synthetic data has no "Deleted" reports, so that class gets weight 0). The
script itself is not in this repository.

| Hospital's model reading… | Caught at 96% specificity | Its own cutoff method (Youden) | Grade accuracy |
|---|---|---|---|
| Report as submitted | 91.6% (369) | 89.8% at 98.2% specificity | 85.1% |
| Original inputs, including manager comments and unit actions | 93.8% (378) | 93.8% at 95.9% specificity | 85.9% |

- On equal inputs, DistilBERT (94.3%) catches about 11 more harmed patients.
- With the after-review fields the hospital's model reaches 93.8%, about a
  tie; those fields are worth about 2 points to it here.
- The hospital's reported 95.2% was measured on real data with a random
  split; on this data and split its own code scores 93.8%.
- The hospital's model is better at the exact letter grade (85–86% vs 79%).
- Its input builder writes the literal text "nan" for empty fields; this
  project's builder leaves them out.

Results: `experiments/sponsor_comparison/`. Running the script on current
`transformers` needs three changes: `compute_loss` takes
`num_items_in_batch=None`, `evaluation_strategy` is now `eval_strategy`, and
`Trainer(tokenizer=...)` is now `processing_class=`.

## Event-type pipeline (`11-buckets`)

```mermaid
flowchart TD
    A["Report\n23 raw columns"] --> B["Same submission-time fields;\nEvent Type itself is the answer"]
    B --> C["Same one-string format"]
    C --> D["MiniLM sentence embedding\n384 numbers"]
    D --> E["Head A: 11-way event type"]
    D --> F["Head B: harmed or not\n(uses Head A's probabilities)"]
    E --> F
```

| Metric (from the `11-buckets` README) | Value |
|---|---|
| Event-type accuracy (11-way) | 87.3% |
| Harm recall (with event-type hint) | 95.7% ± 1.3% |
| Harm precision (with hint) | 8.1% ± 0.3% |
| Harm PR-AUC, with / without hint | 0.472 / 0.466 |

Rebuilding the architecture here (`experiments/combined_mtl.py`) gave 83.1%
event-type accuracy, the same ballpark. For the harm question, this
repository's model is far stronger (PR-AUC 0.871 vs 0.472; precision at about
95% recall 28.9% vs 8.1%), so the analyst app uses this repository's model for
severity and `11-buckets` only for the event type.

In the app, the two meet only in the per-report record: for the example
report above, severity says grade E with a 61% triage score, and event type
says Fall.
