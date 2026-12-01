# Harm Severity Grader

Grades free-text patient safety incident reports on the 10-grade PSRS harm
scale (A through I) so reviewers can triage the highest-risk reports first
instead of reading every one. One model produces three outputs:

- **Letter grade** (A, B1, B2, C, D, E, F, G, H, I)
- **3-bucket label**: `none` / `some` / `serious`
- **Triage score**: a calibrated probability that the patient was harmed,
  plus a flag for priority review

This repo covers the severity/triage requirement and also holds the team's
analyst app (`analyst_app/`), which ranks uploaded reports for review and
shows severity, event type, similar past reports, recurring themes with
weekly and monthly trends, and medications by department. Event-type
classification itself lives in the separate `11-buckets` repo.

New to the project? Start with [PROJECT_GUIDE.md](PROJECT_GUIDE.md): goal,
status, layout, rules and who owns what. See [PIPELINE.md](PIPELINE.md) for
diagrams and full per-experiment detail. Running on the sponsor's real data:
[SPONSOR_CONTAINER.md](SPONSOR_CONTAINER.md). Hosting and HIPAA:
[DEPLOYMENT.md](DEPLOYMENT.md). Stretch goal (unreported events in clinical
notes): [STRETCH_FEASIBILITY.md](STRETCH_FEASIBILITY.md).

## Open the app

You need Python 3.11, Node.js 18+, and the dataset file from the team's shared
capstone files.

```bash
git clone https://github.com/AI-Assisted-System-Capstone/3-bucket-grader.git
cd 3-bucket-grader
mkdir -p data   # copy LOCAL_ONLY_student_facing_candidate.parquet into data/
./start_app.sh --demo
```

Open **http://127.0.0.1:8000** in a browser. The first run sets everything up
(5–10 minutes) and loads 1,300 reports from the dataset so every page has
something to show. Later, `./start_app.sh` starts it in seconds. Stop with
Ctrl-C. Everything runs on your computer; no report leaves it.

Event types appear only if the `11-buckets` repo is cloned next to this folder
and its model is trained once: put the dataset CSV in `11-buckets/` as
`LOCAL_ONLY_student_facing_candidate (1).csv`, then run
`python src/prepare_data.py` and `python src/baseline.py` there (see its
README). Without it the app still works and shows event type as unavailable.

### Online demo for the sponsor

A password-protected copy runs on Google Cloud Run, with the sponsor's
synthetic dataset only. It is not a HIPAA-compliant setup and must never hold
real reports; how the hospital would run it is in [DEPLOYMENT.md](DEPLOYMENT.md)
and on the app's Guide page.

```bash
cd analyst_app
# 1. Grade Sept 1 – Oct 24 into a new workspace; keep Oct 25–31 as daily
#    exports for the Guide page's practice upload (about 12 minutes)
MIDAS_MAX_PATTERN_EVENTS=20000 .venv/bin/python bulk_load.py \
  --database local_state/hosted.sqlite3 --start 2024-09-01 \
  --holdback 2024-10-25 --end 2024-10-31 --tutorial-dir local_state/tutorial_exports
cd ..
# 2. Publish (needs `gcloud auth login` and a project with billing on)
analyst_app/.venv/bin/python cloudrun/deploy.py --database analyst_app/local_state/hosted.sqlite3 \
  --tutorial-dir analyst_app/local_state/tutorial_exports --password '<shared password>'
# Code-only redeploy later: add --skip-data
```

`cloudrun/deploy.py` puts the graded database, the models and the tutorial
exports in a **private** Cloud Storage bucket, keeps the password in Secret
Manager, builds the image with Cloud Build and runs one Cloud Run instance
(4 CPUs, 16 GB) under a service account that can read only that bucket and that
secret. It scales to zero when unused, so the first visit after a quiet spell
takes about a minute to wake up, and reviewer decisions reset when it restarts.
Visitors open the printed `https://midas-demo-….run.app` link and type the
shared password. `bulk_load.py` is also how a hospital would load its first
batch of past reports. (`space/deploy.py` does the same for a Hugging Face
Docker Space, which now needs a paid account.)

### What each page is for

| Page | What a reviewer does there |
|---|---|
| **Overview** | Upload the day's MIDAS export (**Upload MIDAS export**), see how many reports to review first, how many are new kinds of events, and the themes that rose most last week. |
| **Review queue** | Work from the top. Each report shows its priority (**Review first / Review next / Routine**) and why, the AI's suggested grade in words (e.g. "E – Temporary harm, treated") and its chance of harm. Filter by review status, priority, location, service, event date or uploaded file; filters in use are highlighted. |
| **Report page** | An at-a-glance strip (priority and why, AI grade, event type, where, when, medications, possible factors), the narrative, the AI's grade on an A–I scale with how sure it is and the words behind the score, similar earlier reports with the reasons they matched, and the themes it belongs to. A compact decision card stays in view: record your grade and event type, then go to the next report. |
| **Themes & trends** | Reports grouped into about 15 safety areas (Medication, Falls, Lab & specimens, ...), each opening into its themes with an example sentence. Week or month counts, filtered by location, service or AI-suggested harm; spikes are boxed; **any number opens the reports behind it**. "Rising this week" ranks themes by how far last week rose above a usual week. Themes regroup by themselves after about a day's worth of uploads (300 reports). |
| **Medications** | "What stands out": drugs whose share of a department's medication reports is at least twice the hospital-wide share (3+ reports), ranked; and a drug-by-department grid. Any row or number opens its reports. |
| **Search reports** | Describe an event in plain words, or pick an example search; filter by location, service and dates. Reports containing the exact words typed (e.g. a drug name) are boosted. |
| **Guide** | How to use the app, a glossary, practice files, and a **guided tour** that walks a new user through each page, an upload and a review. |

Three parts are keyword rules, not AI, and the app labels them that way:
contributing factors ("handoff", "pump", "mislabeled", ...), the reasons two
reports matched, and a safety rule that always puts reports mentioning a death
or cardiac arrest in **Review first** (on the 80,000-report set the death
phrases catch 155 of the 167 grade I reports). All of these are in
`analyst_app/backend/explain.py`.

### Sponsor requirements in the app

| Requirement | Where |
|---|---|
| PSRS grade A–I and harmed / not harmed, high sensitivity | Severity model (below); review queue and report page |
| Why a report was flagged | "Why this score" words; priority reason on every row |
| Similar cases and why they're linked | Report page and Search: snippet, AI grade, and reasons (same medication, event type, location, service, shared factors, shared words) |
| Search with date, location and service filters | Search reports |
| Themes over time, weekly and monthly, spikes, filter by department and severity | Themes & trends, and each theme's page |
| Readable theme names a person can rename | Names use words distinctive to the theme; **Rename this theme** keeps the name across updates |
| Medication patterns by department | Medications |
| New kind of event | "New kind of event" tag, overview card and queue filter |

## Data

Synthetic MIDAS-style dataset: 80,000 reports, 23 columns. 67,003 are usable
after dropping rows with no harm score or no narrative text.

| Bucket | Grades | Meaning |
|---|---|---|
| `none` | A, B1, B2, C, D | Unsafe condition, near miss, or no harm |
| `some` | E, F | Temporary harm, treated (incl. added hospitalization) |
| `serious` | G, H, I | Permanent harm, near death, or death |

**Split by date**, decoded from the `Event No.` prefix, so the model is always
tested on reports from a later month than it trained on:

| Bucket | Train (Jan–Aug) | Val (Sep) | Test (Oct) |
|---|---|---|---|
| `none` | 42,523 (84.9%) | 8,245 (95.9%) | 7,909 (95.2%) |
| `some` | 7,209 (14.4%) | 339 (3.9%) | 383 (4.6%) |
| `serious` | 359 (0.7%) | 16 (0.2%) | 20 (0.2%) |

Training over-samples harm cases on purpose; validation and test reflect the
natural rate.

## Model inputs (leakage-safe)

The model only reads what's available when a report is submitted:

- `event_comments`, the reporter's narrative
- A short labeled prefix of intake fields: unit (`Location Name`), service
  (`Encounter Service`), age band, and prescribed / administered / suspect
  medication and dose

These fields are **never** used, because they're filled in after a safety
officer reviews the report and would leak the answer:
`manager_comments`, `unit_actions_taken`, `shareable_lessons`,
`HPI Designation`, `Analyst-Report Type`, and Level of Investigation
(`Level of Invet`). These are the `EXCLUDED_COLUMNS` in `data_pipeline.py`,
which asserts on every load that none of the six reach the model.

## Workflow

```
data_pipeline.py            load → drop leaked fields → build input text → date split → derive labels
        │
severity_model.py           train TF-IDF + LogReg on 10 grades → derive bucket + triage score
        │                   → pick cutoff on Sep → calibrate on Sep → evaluate on Oct → save
        │
severity_model_extended.py  sponsor comparison, operating-point menu, per-day recall@k,
        │                   subgroup breakdown with confidence intervals, explanations
        │
rolling_evaluation.py       retrains month by month (test Mar–Oct) to score 303 serious
        │                   cases instead of October's 20; a development metric
        │
predict.py                  load severity_model/ → score a CSV/parquet of new reports
        │
prefill_extra_fields.py     HPI Designation classifier (pre-fill helper)
```

### How the model works

1. **Text to features:** TF-IDF on unigrams and bigrams, top 20,000 features,
   English stop words removed. It uses a custom token pattern so hyphenated
   terms like "X-ray" stay intact.
2. **Classifier:** multinomial logistic regression on all 10 grades, with
   `class_weight="balanced"` to handle the heavy imbalance.
3. **Derived outputs:** the 3-bucket label sums each group's grade
   probabilities. The triage score is the summed probability of grades E–I.
4. **Cutoff:** picked on September (validation) as the highest cutoff that
   still reaches ≥95% recall on harm cases, then frozen and applied to
   October unchanged. The 95% target is this project's own default, not a
   documented sponsor requirement.
5. **Calibration:** Platt scaling fit on validation, so the triage score reads
   as a real probability despite training's inflated harm rate.

### Running it

Scripts need Python 3.11; `pip install -r requirements.txt` installs
everything (the production pipeline only needs the first block). The dataset
isn't in the repo: copy or symlink the sponsor's parquet file to
`data/LOCAL_ONLY_student_facing_candidate.parquet` (gitignored), or set
`SEVERITY_DATA_PATH` to its location.

```bash
python3 severity_model.py            # trains, evaluates, saves to severity_model/
python3 severity_model_extended.py   # extended evaluation
python3 rolling_evaluation.py        # month-by-month evaluation of the serious tier (a few minutes)
python3 prefill_extra_fields.py      # HPI Designation classifier
python3 -m pytest                    # safety-critical checks (no dataset needed)
```

Experiments and superseded models live in `experiments/` (see its
[README](experiments/README.md)). They import the pipeline modules, so run
them from the repo root as modules, e.g. `python3 -m experiments.error_analysis`,
which lists the harmed patients the saved production model fails to flag.

### Main model: DistilBERT

DistilBERT is the main severity model (decided Nov 30). In the app it sets the
grade, the chance of harm and the review flag; the word-counting model stays
for the "Why this score" words, since DistilBERT can't point to single words.
Its cutoff was re-tuned on September only (`experiments/distilbert_retune.py`):
set to catch 96% of September's harmed patients, a one-point margin because a
95% cutoff fell short the next month in 5 of 7 earlier rolling folds.

| October 2024 (403 harmed) | DistilBERT, Sept-96% cutoff | Word-counting model |
|---|---|---|
| Harmed patients flagged | 95.5% (385) | 96.0% (387) |
| Serious (G–I) missed | 0 of 20 | 2–3 |
| Reports flagged for review | 12.1% | 16.1% |
| Flagged reports that were harmed | 38.3% | 28.9% |
| Sensitivity at 96% specificity | 93.3% | 90.3% |

So analysts read about a quarter fewer flagged reports for the same goal, at
the cost of 2 fewer harmed patients flagged on October. DistilBERT is trained
on a GPU and isn't in git (`distilbert_output/`, gitignored); without that
folder the app and `predict.py` use the word-counting model. It was trained
once (one seed); repeat runs were dropped for time. The re-tuned cutoff
(0.1099) is in `distilbert_results/grade_len256_september_retune.json`; with an
older copy of the model folder, run `python3 -m experiments.distilbert_retune`
once to apply it.

### Scoring new reports

```bash
python3 predict.py reports.parquet -o scored.csv   # .csv or .parquet in and out
```

`predict.py` needs a trained `severity_model/` (run `severity_model.py` once;
the `.joblib` files aren't committed). To score with the fine-tuned DistilBERT
instead, add `--model distilbert`; it loads `distilbert_output/grade_len256/final/`,
which `python3 -m experiments.finetune_distilbert --target grade --max-length 256`
writes (gitignored; `--model-dir` points elsewhere). The output columns are the same. The input needs an `event_comments`
column; the intake fields (`Location Name`, `Encounter Service`, age and
medication columns) are used when present and treated as blank when absent.
Post-investigation columns such as `manager_comments` can be in the file:
they're dropped before scoring. Output has one row per input row, in order:

| Column | Meaning |
|---|---|
| `event_no` | `Event No.`, if the input has it |
| `grade` | predicted letter grade |
| `bucket` | `none` / `some` / `serious` |
| `p_none`, `p_some`, `p_serious` | bucket probabilities (sum to 1) |
| `triage_score_raw` | summed E–I probability, which the cutoff applies to |
| `triage_probability` | calibrated probability the patient was harmed |
| `flagged` | `triage_score_raw` ≥ the cutoff frozen on September |

The narrative isn't copied to the output. Scoring the raw October file this
way reproduces `evaluation.json` exactly (recall 96.0%, precision 28.9%,
exact-grade accuracy 76.6%).

### Tests

`tests/` covers the excluded-column assertion (including that leaked columns
in an input file don't change scores), `Event No.` split decoding, the
grade → bucket mapping, `bucket_probs` summing to 1 (including a model
missing a grade and shuffled class order), and a save → load → score round
trip through `predict.py`. The rolling-fold tests check that each fold
trains only on months before its cutoff and test months, no report is tested
twice, and the last fold is the production split. One extra test runs against
the real `severity_model/` when it's been trained, and is skipped otherwise.

Outputs in `severity_model/`: `evaluation.json`, `extended_evaluation.json`,
`rolling_evaluation.json` and `config.json` are committed; the `.joblib` model
files are gitignored.

## Results

All numbers are on the October test set (8,312 reports), from
`severity_model/evaluation.json` and `extended_evaluation.json`.

### Triage (harmed vs. not harmed)

At the production cutoff (0.236):

| Metric | Value |
|---|---|
| Recall | **96.0%** |
| Precision | 28.9% |

### Letter grade (10-way)

Exact accuracy 76.6%, mean absolute error 0.39 grades, quadratic-weighted
kappa 0.72.

### 3-bucket (derived)

| Bucket | Precision | Recall | Test cases |
|---|---|---|---|
| `none` | 0.99 | 0.99 | 7,909 |
| `some` | 0.76 | 0.83 | 383 |
| `serious` | 0.62 | 0.75 | 20 |

Macro F1: 0.82.

### Serious tier, rolling evaluation (development metric)

October has only 20 G/H/I cases, so `rolling_evaluation.py` repeats the
production split month by month: train on all earlier months, pick the cutoff
on the next month, test on the month after. Testing March through October
scores **303 serious cases**, each by a model that never saw its month. The
last fold is the production split and reproduces its cutoff. Numbers are from
`severity_model/rolling_evaluation.json`.

| G/H/I cases | Flagged by triage cutoff | Labelled `serious` |
|---|---|---|
| All, Mar–Oct | 297 / 303 = 98.0% (95% CI 95.7–99.1%) | 157 / 303 = 51.8% (46.2–57.4%) |
| Grade G | 68 / 69 = 98.6% | 13 / 69 = 18.8% (11.4–29.6%) |
| Grade H | 109 / 112 = 97.3% | 76 / 112 = 67.9% (58.7–75.8%) |
| Grade I | 120 / 122 = 98.4% | 68 / 122 = 55.7% (46.9–64.2%) |
| Mar–Aug only (oversampled months) | 263 / 267 = 98.5% (96.2–99.4%) | 133 / 267 = 49.8% |
| Sep–Oct only (natural harm rate) | 34 / 36 = 94.4% (81.9–98.5%) | 24 / 36 = 66.7% |

How to read it:

- **Use it to compare models, not as a headline.** January–August informed
  every modelling choice, so October alone is still the final test.
- **The triage cutoff is close to its ceiling on this tier** (6 misses in
  303), so it can't show much improvement. The `serious` label (146 misses)
  and the share of serious cases caught at a 5% false-alarm rate
  (277 / 303 = 91.4%) leave more room.
- **The `serious` label is the weak spot, grade G most of all.** About four of
  five permanent-harm reports are flagged for review but not labelled `serious`.
- **The `serious` label needs training data.** It labels 28% of serious cases
  correctly in the March fold (trained on January alone) and 52–75% in the
  last six folds, so the pooled 51.8% understates the production model.
- **Precision and flag rate are not pooled.** January–August oversamples harm
  (about 15% of reports versus 4–5% in September and October), which inflates
  both; the per-fold values are in the JSON.
- **March–August may be slightly easier than a natural month.** 98.5% versus
  94.4% flagged, but with 36 natural-rate cases the intervals overlap and the
  gap can't be confirmed.

### Compared with the sponsor's model

The sponsor reports one number for their model: **95.2% of harmed patients
caught, while 96% of reports with no harm are correctly left alone**. To
compare fairly, we ran the sponsor's own training code on our dataset, with
our month-based split, and scored every model the same way on the same
October reports (403 harmed patients). Each model was trained once.

| Model | What it reads | Harmed patients caught |
|---|---|---|
| Our current model (word-counting, `severity_model.py`) | Report as submitted | 90.3% (364) |
| Our word-counting model, improved settings | Report as submitted | 91.6% (369) |
| Sponsor's model (Clinical-Longformer) | Report as submitted | 91.6% (369) |
| Sponsor's model, their original inputs | Report **plus** manager comments and unit actions | 93.8% (378) |
| **Our DistilBERT model** | Report as submitted | **94.3% (380)** |
| *Sponsor's reported number* | *Their real data, random split, plus manager comments and unit actions* | *95.2%* |

What this shows, in plain terms:

- **Given the same information, our DistilBERT model beats the sponsor's
  model**: 94.3% vs 91.6%, about 11 more harmed patients caught.
- **Even when their model also reads the manager comments and unit actions,
  it doesn't beat ours** (93.8% vs 94.3%, a 2-patient difference, so
  roughly a tie). Those two fields are written after the event is reviewed,
  so they partly give away the answer, and our model doesn't use them.
- **Those after-review fields are worth about 2 points** to the sponsor's
  model (91.6% → 93.8%).
- **The rest of the gap to 95.2% comes from their setup, not a better
  model.** On our data and split, their own code scores 93.8%. Their 95.2%
  was measured on real hospital data with a random split.
- **DistilBERT also raises fewer false alarms.** At the cutoff picked on
  September, it flags 10.7% of October reports and 43% of the flagged ones
  are real harm cases. Our current model flags 16.1%, with 29% real harm
  cases. Its recall at that cutoff came in at 94.8%, just under the 95%
  target, so the cutoff needs a small adjustment.
- **The sponsor's model is better at the exact letter grade** (85–86%
  correct, vs 79% for DistilBERT and 77% for our current model). Ours is
  better at the triage question: was the patient harmed?

All of this is on synthetic data, so the numbers will shift on real reports.
Details, including the combined event-type model, are in
[PIPELINE.md](PIPELINE.md). The DistilBERT results are in `distilbert_results/`
and the sponsor-model results in `experiments/sponsor_comparison/`. The
sponsor's code itself isn't in the repo.

## Known issues and limitations

- **Some serious cases are missed.** 2–3 of the 20 G/H/I test cases fall below
  the production cutoff. Their narratives use hedged, near-miss language
  ("could have received an incorrect dose") rather than outcome words.
  A cutoff of about 0.152 catches all of them, at roughly 25 more false
  alarms per day. That cutoff was fit on test, so it's optimistic.
- **Validation can't tune for those misses.** Every September G/H/I case
  scores ≥0.350, while October's misses score 0.152–0.310.
- **The serious tier is tiny.** 20 test cases (6 G, 14 H, 0 I) and 16 validation
  cases, so `serious` metrics have wide confidence intervals and grade I isn't
  evaluated at all. The rolling evaluation above covers 303 cases (122 grade
  I) as a development metric.
- **Rare grades are weak on their own.** B1 F1 is 0.21 and G F1 is 0.55. The
  letter-grade macro F1 is 0.59, versus 0.82 once grades are grouped into
  buckets.
- **Precision is low at the default cutoff.** About 7 in 10 flagged reports are
  false alarms. That's the cost of the 95% recall target.
- **Narrative/label mismatch.** Many false negatives say "no harm noted" while
  carrying a harm grade. This could be real, or noise from the synthetic data.
- **Synthetic data only.** No real-data validation. Public alternatives were
  checked: NRLS/LFPSE and SAFRON are access-gated, FAERS has no narrative text,
  and IFMIR has no severity labels.
- **No template-overlap check.** There's no archetype ID column, so near-duplicate
  templates across train and test can't be ruled out.
- **Subgroup results are inconclusive.** Recall intervals overlap across all
  services, and subgroup membership is generator-assigned, not real.
- **Some fields aren't modeled.** Level of Investigation isn't modeled because 98%
  of rows have one value, which leaves too few RCA cases.

### In the analyst app

- **Grade and chance of harm can disagree.** The letter grade is the model's
  most likely grade; the chance of harm is the calibrated probability. When
  they point different ways the report page says so. A report that says
  "no ROSC. Death confirmed." can still get grade D, which is why the
  death/cardiac-arrest safety rule exists.
- **Keyword rules miss and over-match.** Contributing factors and link reasons
  are phrase rules. They don't understand negation ("code blue was not
  called"), and a factor is a hint to check, not a finding.
- **"Unusual" medications point where to look.** A high share in one
  department can come from how much that unit orders or reports, not from
  over-prescribing.
- **Novelty needs history.** A report is only judged once 200 earlier reports
  from the past year exist, so the first weeks of data are never flagged; about
  5% of judged reports are flagged by design.
- **Similar reports are right about half the time.** Precision@5 is 0.44 on
  a 20-report labelled set; matches for events described by circumstance
  (staffing, missing supplies) are weakest. See
  [analyst_app/evaluation/](analyst_app/evaluation/README.md).
- **No logins, roles or hosting yet.** The app runs on one computer. Real
  reports are PHI, so hosting needs a HIPAA-covered setup (see "Where to host"
  below).

## Open tasks

### Code improvements

- [x] **Add a prediction entry point.** `predict.py` loads `severity_model/`
      and scores a CSV/parquet file (see *Scoring new reports*).
      `demo_predict()` now goes through it too.
- [x] **Add tests for the safety-critical pieces.** `tests/`, run with
      `python3 -m pytest tests`.
- [x] **Separate production code from experiments.** `baseline_grader.py`,
      `ordinal_vs_coarse.py`, `combined_mtl.py`, `augment_rare_grades.py` and
      `error_analysis.py` (and the DistilBERT, leakage-check and Longformer
      experiments) are in `experiments/`; `data_pipeline.py`,
      `severity_model.py`, `severity_model_extended.py`,
      `rolling_evaluation.py` and `predict.py` are the pipeline.
- [x] **Point `error_analysis.py` at the production model.** It loads
      `severity_model/` and applies the frozen cutoff; on October it lists the
      16 of 403 harmed patients not flagged.
- [x] **Add `requirements.txt`**, with versions pinned to the environment
      the results were produced in.
- [x] **Rolling evaluation of the serious tier.** `rolling_evaluation.py`
      scores 303 G/H/I cases instead of October's 20 (see *Results*).
- [x] **Bring the analyst app into this repo.** `analyst_app/` uses this
      repo's saved severity model by default.

### Experiments

- [x] **Train DistilBERT on all 10 grades, reading longer reports.** Done at
      256 tokens (cuts off 2% of reports, vs 26.5% at 128). It catches 94.3%
      of harmed patients at 96% specificity, vs 90.3% for the current model.
      See *Compared with the sponsor's model*.
- [x] **Run the sponsor's Clinical-Longformer head-to-head.** Done on our data
      and split, twice: with their original inputs (93.8%) and with only
      the report as submitted (91.6%).
- [x] **Retry the combined model on a fine-tuned encoder.** Done with
      `experiments/combined_finetune.py`. Giving the severity model the
      predicted event type made no difference to catching harm (93.8% with
      and without it). It caught all 20 serious October cases, but so did
      the same model without the hint, and 20 cases is too few to be sure.
- [x] **Try cheap improvements to the word-counting model.**
      `experiments/improve_sensitivity.py` tested 11 settings on June–September.
      The best (letter-level features, C=4) reached 91.6% on October, vs 90.3%.
- [x] **Decide whether DistilBERT replaces the current model.** Yes; see
      "Scoring new reports". The app loads it; `predict.py --model distilbert`.
- [ ] **Train DistilBERT more than once.** Dropped for time; every DistilBERT
      number is from one training run, a stated limitation.
- [ ] **Target the "quiet" serious misses.** Try features for hedged,
      potential-harm phrasing, or a second-stage check for reports that
      mention a high-risk medication or event but score low. Wait until the
      sponsor answers whether these are real or label noise.
- [ ] **Cluster drug names.** Medication fields are in the input, but semantic
      grouping of drug names hasn't been built.

### Sponsor and team answers

- [x] **Letter grade or harmed / not harmed?** Both. The app shows the A–I
      grade and the harm probability side by side ("Grade E · 95.5% harm"),
      plus the priority flag.
- [x] **Triage cutoff policy:** reviewers can handle extra reports, so aim to
      catch every serious case. Choose the cutoff on September or the rolling
      folds (March–September), never on October.
- [x] **Is Event Type filled in at intake?** No, a reviewer fills it in
      later. So it is never a model input, and the `11-buckets` event-type
      model is useful in the app.
- [x] **Narrative/label mismatch** (reports that say "no harm noted" but carry
      a harm grade): the sponsor can't say how common this is in the real
      data. In the synthetic data it's 529 of 8,326 harmed reports (6.4%).
      This stays a stated limitation.
- [x] **Archetype IDs:** not available. We can't check whether the same
      report templates appear in both training and test months, so test
      results may be somewhat optimistic. This stays a stated limitation.
- [ ] **Where to host the test version:** the sponsor doesn't know yet. Our
      proposal is in [DEPLOYMENT.md](DEPLOYMENT.md): inside the hospital (or the
      hospital's own BAA-covered cloud account), never a student-owned host;
      until then, the sponsor container returns aggregate results only.
- [ ] **Are the missed serious cases real or label noise?** Raise this at the
      Safety Officer shadowing session.

## Next steps: who does what

Simple next tasks for each of us, based on what each person has already
built. Pick the first one in your list to start. Work on a branch, open a
pull request, and tick the task here when it's merged. If a task needs
something from someone else, it says so.

### Devanshi (severity model, repo)

- [x] **Decide if DistilBERT becomes our main model.** Yes (Nov 30): fewer
      reports to read for the same harm goal, no serious case missed in October.
- [x] **If yes, fix its cutoff on September.** Set for 96% recall on September
      only; October came in at 95.5% (385 of 403), above the goal.
- [x] **Ask the sponsor the open questions.** Answers are under "Sponsor
      and team answers" above.
- [ ] **Send the sponsor the head-to-head results.**
- [ ] **Keep README and PROJECT_GUIDE.md up to date** as tasks get done.

### Madhura (prediction tool, tests, DistilBERT script)

- [x] **Let `predict.py` use DistilBERT as well as the current model.**
      `--model distilbert`; `finetune_distilbert.py --target grade` now saves
      its model, tokenizer, calibrator and September cutoff to `final/`
      (`distilbert_model.py`). Untested on a real trained model until it's
      been re-run once with this change.
- [ ] ~~**Run `finetune_distilbert.py` 2 more times with different `--seed`s.**~~
      Dropped for time (no GPU access before the deadline).
      The option is added (seed 42 is the committed run; others write
      `..._seed<S>.json`), but the runs still need a GPU. Every result we have is from one run, so
      this shows how much the numbers move by chance. Each run takes about
      40 minutes on a server GPU.
- [x] **Fix the test that depends on one example.**
      `test_saved_production_model_loads_and_scores` checks that one specific
      report gets flagged, so it can break after any retrain. Check the
      outputs make sense (probabilities add up, the right columns exist)
      instead of one exact answer.
- [x] **Add tests for DistilBERT loading and scoring**, like the ones for the
      current model (`tests/test_distilbert.py`, using a tiny random model, so
      no GPU or download; skipped if torch/transformers aren't installed).

### Alana (rolling evaluation)

- [x] **Run the rolling evaluation on the improved word-counting settings**
      (`python3 -m experiments.rolling_improved`, results in
      `experiments/rolling_improved_results.json`). Mar–Oct, same 303 serious
      cases: unharmed reports flagged 11.4% vs 14.2% (about a fifth fewer false
      alarms) at the same harm recall (94.9% vs 94.8%); serious cases labelled
      `serious` 183 vs 157 (McNemar p < 0.001); non-serious labelled serious 14
      vs 22. Serious cases flagged for review 294 vs 297 (3 fewer, p = 0.25, not
      significant, but it is the safety-critical number). Worth adopting only
      if the team accepts that trade; October stays untouched for the final
      check.
- [x] **Look into grade G (permanent harm).** Rolling Mar–Oct
      (`python3 -m experiments.rolling_improved`): 68 of 69 grade G reports are
      flagged for review, but only 13 are labelled `serious`; for 29 of the
      other 55 the most likely grade is E. Reading them, most state the outcome
      outright ("permanent nerve damage", "residual deficits") but describe a
      routine kind of event (infiltrated IV, draw from an infusing line, clotted
      specimen), and the model grades by the kind of event. A "permanent harm"
      phrase rule was checked and rejected: it matches 1,667 reports, only 55
      of them grade G, mostly because of negations ("no permanent damage").
      With letter chunks and C=4, 22 of 69 are labelled serious. The report
      list is in `severity_model/rolling_grade_g_not_serious.csv` (gitignored).
- [ ] ~~**Run the rolling evaluation for DistilBERT.**~~ Dropped for time: it
      retrains once per month and needs several GPU hours.

### Rushil (app backend, patterns)

- [x] **Connect the event-type model.** The app now loads it from
      `../11-buckets` when that repo is checked out next to this one and its
      `outputs/baseline/model_seed0.pt` exists (train it with
      `src/prepare_data.py` then `src/baseline.py` in `11-buckets`).
- [x] **Switch the app's severity model to DistilBERT.** The app uses it when
      `distilbert_output/grade_len256/final/` exists (`MIDAS_SEVERITY_MODEL`
      = `auto` / `distilbert` / `tfidf`), with the word-counting model for
      "Why this score".
- [x] **Check how good the "similar reports" are.** 20 October reports × 5
      matches labelled: precision@5 **0.44**, top match related 50% of the time,
      at least one related match for 15 of 20, and every "Very similar" (≥ 0.80)
      match was related. Method, labels and next steps in
      [analyst_app/evaluation/](analyst_app/evaluation/README.md). A second
      labeler should confirm the labels.

### Ananya (app frontend, demo)

- [x] **Load the real synthetic dataset into the app.** Rushil's
      **Upload MIDAS export** button takes an `.xlsx` export (up to 500
      reports per file), scores every report and ranks them for review.
- [x] **Show why a report was flagged.** The report page has a "Why this
      score" box: the words in that report that raised (and lowered) its harm
      score most, the strongest in bold (hover for points).
- [x] **Make a short demo walkthrough for the sponsor**: 9 screenshots with
      one line each, in `LOCAL_ONLY_demo_walkthrough/` (gitignored because the
      screenshots show synthetic report text; regenerate with
      `./start_app.sh --demo`). Share it directly, not through this public
      repo.
- [ ] **Have someone outside the team try the app** for 10 minutes and write
      down where they got confused. Two rounds of structured walkthroughs (a
      first-time analyst, a safety manager, a usability heuristic check) were
      done and fixed on Nov 30; the first-time analyst tasks went from 3/5 to
      5/5 done unaided. A real outside person is still needed.

### Done for the whole app (Nov 30)

- [x] **Explain why similar reports matched**, with search filters (location,
      service, dates) and exact-word boosting.
- [x] **Themes over time by week or month**, filtered by location, service and
      AI-suggested harm, with spikes marked; readable, renamable theme names.
- [x] **Medications by department**, flagging unusually common drugs.
- [x] **Usability pass** from three structured reviews (first-time analyst,
      safety manager, UX heuristics): one priority vocabulary, grades in
      words, plain labels, deaths reviewed first, narrow-screen layout.

### Everyone

- Pull `main` before you start, and run `python3 -m pytest` before you push.
- Never use the after-review fields, never tune anything on October, and
  never commit data (see the rules in PROJECT_GUIDE.md).
