# MIDAS Harm Severity Grader and Analyst App

Tools that help patient-safety reviewers triage free-text incident reports
(MIDAS reports) without making the official decision for them:

- **Severity model:** grades each report on the 10-grade PSRS harm scale
  (A, B1, B2, C, D, E, F, G, H, I), groups the grade into `none` / `some` /
  `serious` harm, and gives a calibrated probability that the patient was
  harmed, with a flag for priority review.
- **Analyst app** (`analyst_app/`): a local web app that ranks uploaded
  reports for review and shows, for each one, the suggested grade and why,
  similar earlier reports, recurring themes with weekly and monthly trends,
  and medication patterns by department. Optional sign-in with Microsoft and
  an audit log of who reviewed which report.

Everything runs on a single computer or a hospital-managed server. No report
text is sent to an outside AI service. All development and every number in
this repository used a **synthetic** MIDAS-style dataset; no real patient
reports were used.

## Documentation

| Document | Contents |
|---|---|
| This README | Overview, quick start, the app's pages, the model and its results, limitations |
| [analyst_app/README.md](analyst_app/README.md) | The analyst app: architecture, configuration, how themes, trends and novelty work, API, tests |
| [PIPELINE.md](PIPELINE.md) | Model design, full results and every experiment tried, with findings |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Hosting with real reports (PHI, HIPAA) and what is needed first |
| [SIGN_IN.md](SIGN_IN.md) | Sign-in with Microsoft and the audit log |
| [EVALUATION_CONTAINER.md](EVALUATION_CONTAINER.md) | Scoring the model on real labelled reports inside the hospital, returning aggregate numbers only |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Repository layout, development setup, tests and the rules that protect the results |
| [UNREPORTED_EVENTS.md](UNREPORTED_EVENTS.md) | Feasibility assessment: finding unreported safety events in clinical notes |
| [experiments/README.md](experiments/README.md) | Experiment scripts and their outcomes |

## Quick start

Requirements: Python 3.10–3.12 (3.11 recommended), Node.js 18 or newer, about
6 GB of disk space, and an internet connection for the first run.

```bash
./start_app.sh            # start the app (sets everything up on the first run)
./start_app.sh --demo     # same, and load 1,300 sample reports from the dataset
```

Then open **http://127.0.0.1:8000**. The first run installs the Python
packages, downloads a public text model and builds the web pages (5–10
minutes); later starts take seconds. Stop with Ctrl-C. Uploaded reports and
reviewer decisions are kept in `analyst_app/local_state/`.

The first start also trains the severity model if its files
(`severity_model/*.joblib`) are missing, which needs the dataset (see
[Data](#data)). A release package built with `packaging/package_for_sponsor.py`
includes the trained model, so it starts without the dataset; its
`START_HERE.md` has step-by-step setup for macOS, Linux and Windows (WSL).

To fill the app with reports, either upload a MIDAS Excel export on the
**Overview** page, or put the synthetic dataset in `data/` and start with
`--demo`.

**Event types** come from a separate model in the `11-buckets` repository.
To turn them on, clone that repository next to this one and train its model
once (`python src/prepare_data.py`, then `python src/baseline.py`, with the
dataset CSV in that folder; see its README). Without it, event type shows as
unavailable and everything else works.

**Sign-in** is off by default; [SIGN_IN.md](SIGN_IN.md) explains how to turn
on sign-in with Microsoft.

## The analyst app

| Page | Purpose |
|---|---|
| **Overview** | Upload the day's MIDAS export; see how many reports to review first, how many are new kinds of events, and the themes that rose most last week. |
| **Review queue** | Reports in priority order (**Review first / Review next / Routine**) with the reason, the suggested grade in words (e.g. "E – Temporary harm, treated") and the chance of harm. Filters for review status, priority, location, service, event date and uploaded file. |
| **Report page** | Summary strip (priority and reason, suggested grade, event type, location, date, medications, possible contributing factors), the narrative, the suggested grade with its confidence and the words behind the score, similar earlier reports with the reasons they matched, and the themes the report belongs to. A decision card records the reviewer's own grade and event type. |
| **Themes & trends** | Reports grouped into about 15 safety areas (Medication, Falls, Lab & specimens, ...) and themes within them. Weekly or monthly counts, filtered by location, service or suggested harm; spikes are boxed; any number opens the reports behind it. "Rising this week" ranks themes by how far last week rose above a usual week. Themes regroup automatically after about 300 new reports. |
| **Medications** | Drugs whose share of a department's medication reports is at least twice the hospital-wide share (3+ reports), and a drug-by-department grid. |
| **Search reports** | Plain-language search with location, service and date filters; reports containing the exact words typed (e.g. a drug name) rank higher. |
| **Guide** | How to use the app, a glossary, practice files and a guided tour. |
| **Profile** | The signed-in reviewer's details, their 10 most recent reviews (with a searchable list of all of them) and their recent activity from the audit log. |

Three parts are keyword rules rather than AI, and the app labels them as
such: contributing factors ("handoff", "pump", "mislabeled", ...), the
reasons two reports matched, and a safety rule that always places reports
mentioning a death or cardiac arrest in **Review first** (on the full
80,000-report dataset the death phrases catch 155 of the 167 grade I
reports). All three are in `analyst_app/backend/explain.py`.

### Requirements covered

| Requirement | Where |
|---|---|
| PSRS grade A–I and harmed / not harmed, with high sensitivity | Severity model; review queue and report page |
| Why a report was flagged | "Why this score" words; priority reason on every row |
| Similar cases and why they are linked | Report page and Search: snippet, suggested grade and reasons (same medication, event type, location, service, shared factors, shared words) |
| Search with date, location and service filters | Search reports |
| Themes over time, weekly and monthly, with spikes, by department and severity | Themes & trends, and each theme's page |
| Readable theme names that can be renamed | Names use words distinctive to the theme; **Rename this theme** keeps the name across updates |
| Medication patterns by department | Medications |
| New kinds of events | "New kind of event" tag, overview card and queue filter |
| Who reviewed which report | Audit log (with sign-in on); "Saved by" on each decision; Profile page |

## Data

The synthetic dataset has 80,000 reports with 23 columns; 67,003 are usable
after dropping rows with no harm score or no narrative. It is **not** in the
repository. Place the file at
`data/LOCAL_ONLY_student_facing_candidate.parquet`, or set
`SEVERITY_DATA_PATH` to its location. Git ignores data files, and they must
never be committed.

| Bucket | Grades | Meaning |
|---|---|---|
| `none` | A, B1, B2, C, D | Unsafe condition, near miss, or no harm |
| `some` | E, F | Temporary harm, treated (including added hospitalization) |
| `serious` | G, H, I | Permanent harm, near death, or death |

The split is **by date**, decoded from the `Event No.` prefix, so the model is
always tested on reports from a later month than it trained on:

| Bucket | Train (Jan–Aug) | Validation (Sep) | Test (Oct) |
|---|---|---|---|
| `none` | 42,523 (84.9%) | 8,245 (95.9%) | 7,909 (95.2%) |
| `some` | 7,209 (14.4%) | 339 (3.9%) | 383 (4.6%) |
| `serious` | 359 (0.7%) | 16 (0.2%) | 20 (0.2%) |

The training months over-sample harm on purpose; validation and test reflect
the natural rate.

## The severity model

### Inputs (leakage-safe)

The model reads only what is available when a report is submitted:

- `event_comments`, the reporter's narrative;
- a short labelled prefix of intake fields: unit (`Location Name`), service
  (`Encounter Service`), age band, and prescribed / administered / suspect
  medication and dose.

These fields are **never** used, because they are filled in after a safety
officer reviews the report and would leak the answer: `manager_comments`,
`unit_actions_taken`, `shareable_lessons`, `HPI Designation`,
`Analyst-Report Type` and `Level of Invet` (Level of Investigation). They are
the `EXCLUDED_COLUMNS` in `data_pipeline.py`, which checks on every load that
none of them reach the model. Event Type is also filled in by a reviewer
after submission, so it is never a model input either.

### Two models

| | Word-counting model (default) | DistilBERT (optional, recommended) |
|---|---|---|
| What it is | TF-IDF on words and word pairs + logistic regression on all 10 grades (`severity_model.py`) | A small neural language model fine-tuned on all 10 grades, reading up to 256 tokens (`experiments/finetune_distilbert.py`) |
| Training | A few minutes on a laptop CPU | Hours; needs a GPU |
| Included | Trained files ship in release packages; `start_app.sh` trains it if missing | Not included; trained separately |
| In the app | Grade, chance of harm and review flag, unless DistilBERT is present; always supplies the "Why this score" words | Grade, chance of harm and review flag when `distilbert_output/grade_len256/final/` exists |

How the word-counting model works:

1. **Text to features:** TF-IDF on unigrams and bigrams, top 20,000 features,
   English stop words removed, with a token pattern that keeps hyphenated
   terms such as "X-ray" intact.
2. **Classifier:** multinomial logistic regression on all 10 grades, with
   balanced class weights for the heavy imbalance.
3. **Derived outputs:** the 3-bucket label sums each group's grade
   probabilities; the triage score is the summed probability of grades E–I.
4. **Cutoff:** the highest cutoff that still reaches at least 95% recall on
   harmed reports in September (validation), then frozen and applied to
   October unchanged. The 95% target is this project's default, chosen so
   reviewers see nearly every harmed patient; it is not a documented
   hospital requirement.
5. **Calibration:** Platt scaling fitted on September, so the probability of
   harm reads as a real probability despite the over-sampled training months.

### Results (October 2024 test month, 8,312 reports, 403 harmed)

| | Word-counting model | DistilBERT (saved run, cutoff for 96% recall on September) |
|---|---|---|
| Harmed patients flagged (sensitivity) | **96.0%** (387) | 95.5% (385) |
| Unharmed reports not flagged (specificity) | 88.0% | 92.2% |
| Reports flagged for review | 16.1% | 12.1% |
| Flagged reports that were harmed (precision) | 28.9% | 38.3% |
| Serious (G–I) cases missed, of 20 | 2 | 0 |
| Sensitivity at 96% specificity | 90.3% | 93.3% |
| Exact letter grade | 76.6% | 78.9% |
| AUROC | 0.986 | 0.991 (first run) |

DistilBERT gives reviewers about a quarter fewer flagged reports for the same
goal, and missed no serious case in October. It was trained twice: the first
run (used in the comparison below) reached 94.3% sensitivity at 96%
specificity, the second (saved) run 93.3%, which gives a sense of
run-to-run variation. Its cutoff (0.1099) was set on September only, in
`distilbert_results/grade_len256_september_retune.json`; with an older copy
of the model folder, `python3 -m experiments.distilbert_retune` applies it.

Further word-counting results (from `severity_model/evaluation.json` and
`extended_evaluation.json`): mean absolute grade error 0.39, quadratic
weighted kappa 0.72, 3-bucket macro F1 0.82 (`none` 0.99, `some` 0.79,
`serious` 0.68), Brier score 0.014 after calibration. Per-day ranking: a
reviewer reading the top 20 reports of each day sees 89.3% of that day's
harmed patients; the top 50, 97.1%.

### Serious cases over more months (development metric)

October has only 20 serious (G–I) cases, so `rolling_evaluation.py` repeats
the production split month by month (train on earlier months, set the cutoff
on the next month, test on the month after), scoring 303 serious cases from
March to October with models that never saw their month:

| G/H/I cases | Flagged for review | Labelled `serious` |
|---|---|---|
| All, Mar–Oct | 297 / 303 = 98.0% (95% CI 95.7–99.1%) | 157 / 303 = 51.8% (46.2–57.4%) |
| Grade G | 68 / 69 = 98.6% | 13 / 69 = 18.8% |
| Grade H | 109 / 112 = 97.3% | 76 / 112 = 67.9% |
| Grade I | 120 / 122 = 98.4% | 68 / 122 = 55.7% |

Serious cases are almost always flagged for review, but the `serious` label
itself is weak, especially for grade G (permanent harm), which is usually
labelled as temporary harm. January–August informed every modelling choice,
so this is a tool for comparing models; October remains the final test.

### Compared with Penn State Health's existing model

The hospital reports one figure for its own model (Clinical-Longformer): 95.2%
of harmed patients caught while 96% of no-harm reports are left alone. That
model's training code was run on the synthetic dataset with this project's
month-based split, and every model was scored the same way on the same
October reports (403 harmed patients, one training run each):

| Model | Reads | Harmed patients caught at 96% specificity |
|---|---|---|
| Word-counting model (default) | Report as submitted | 90.3% (364) |
| Word-counting model, improved settings | Report as submitted | 91.6% (369) |
| Hospital's model (Clinical-Longformer) | Report as submitted | 91.6% (369) |
| Hospital's model, original inputs | Report **plus** manager comments and unit actions | 93.8% (378) |
| **DistilBERT (first run)** | Report as submitted | **94.3% (380)** |
| *Hospital's reported figure* | *Real data, random split, plus manager comments and unit actions* | *95.2%* |

- Given the same information, DistilBERT catches about 11 more harmed
  patients than the hospital's model.
- With the after-review fields, the hospital's model reaches 93.8%, about a
  tie with DistilBERT. Those fields are worth about 2 points to it here, and
  they are written after the event is reviewed, so they partly reveal the
  answer.
- The rest of the gap to 95.2% comes from the setup (real data, random split)
  rather than the model.
- The hospital's model is better at the exact letter grade (85–86% vs 79%);
  DistilBERT is better at the triage question.

All of this is on synthetic data; numbers will shift on real reports. Details
are in [PIPELINE.md](PIPELINE.md); results are in `distilbert_results/` and
`experiments/sponsor_comparison/`. The hospital's code is not in this
repository.

### Scoring a file of reports

```bash
python3 predict.py reports.parquet -o scored.csv     # .csv or .parquet in and out
python3 predict.py reports.parquet -o scored.csv --model distilbert
```

The input needs an `event_comments` column; intake fields are used when
present. Post-review columns are dropped before scoring, and the narrative is
not copied to the output. Output columns, one row per input row in order:

| Column | Meaning |
|---|---|
| `event_no` | `Event No.`, if the input has it |
| `grade` | Predicted letter grade |
| `bucket` | `none` / `some` / `serious` |
| `p_none`, `p_some`, `p_serious` | Bucket probabilities (sum to 1) |
| `triage_score_raw` | Summed E–I probability, which the cutoff applies to |
| `triage_probability` | Calibrated probability that the patient was harmed |
| `flagged` | `triage_score_raw` is at or above the cutoff set on September |

Scoring the October reports this way reproduces `evaluation.json` exactly.
To train or evaluate the models, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Known limitations

**Model**

- **Some serious cases are missed.** 2 of the 20 October G–I cases fall below
  the word-counting model's cutoff. Their narratives use hedged, near-miss
  language ("could have received an incorrect dose") rather than outcome
  words. Whether such reports are real (harm found later) or label noise in
  the synthetic data is unknown. A cutoff of about 0.152 catches them, at
  roughly 25 more false alarms per day, but that value was fitted on the test
  month and is optimistic. September cannot be used to tune for them: every
  September serious case scores at least 0.350.
- **The serious tier is small.** 20 test and 16 validation cases, so `serious`
  metrics have wide confidence intervals; grade I has no October cases at all.
- **Rare grades are weak.** B1 F1 0.21, G F1 0.55; letter-grade macro F1 0.59
  versus 0.82 once grades are grouped into buckets.
- **Precision is low at the default cutoff.** About 7 in 10 reports flagged by
  the word-counting model are false alarms, the cost of the 95% recall target.
- **Narrative and label sometimes disagree.** 529 of 8,326 harmed reports
  (6.4%) say "no harm noted" while carrying a harm grade; how common this is
  in real data is unknown.
- **Synthetic data only.** No real-data validation yet;
  [EVALUATION_CONTAINER.md](EVALUATION_CONTAINER.md) describes how to run one
  inside the hospital. Public alternatives were checked: NRLS/LFPSE and SAFRON
  are access-gated, FAERS has no narratives, IFMIR has no severity labels.
- **No template-overlap check.** The dataset has no archetype IDs, so
  near-duplicate report templates across training and test months cannot be
  ruled out; results may be somewhat optimistic.
- **Subgroup results are inconclusive.** Recall intervals overlap across all
  services, and subgroup membership in the synthetic data is generator-assigned.
- **DistilBERT was trained twice, not repeatedly.** Its numbers carry
  run-to-run variation of about a point.
- **Level of Investigation is not modelled.** 98% of rows share one value.

**Analyst app**

- **Grade and chance of harm can disagree.** The grade is the single most
  likely grade; the chance of harm sums grades E–I. The report page says so
  when they point different ways. A report that says "no ROSC. Death
  confirmed." can still get grade D, which is why the death and
  cardiac-arrest safety rule exists.
- **Keyword rules miss and over-match.** Contributing factors and match
  reasons are phrase rules. They do not understand negation ("code blue was
  not called"); a factor is a hint to check, not a finding.
- **Unusual medications point where to look.** A high share in one
  department can reflect how much that unit orders or reports, not
  over-prescribing.
- **Novelty needs history.** A report is judged only once 200 earlier reports
  from the past year exist; about 5% of judged reports are flagged by design.
- **Similar reports are related about half the time.** Precision@5 is 0.44 on
  a 20-report labelled set; events described by circumstance (staffing,
  missing supplies) match worst. See
  [analyst_app/evaluation/README.md](analyst_app/evaluation/README.md).
- **Not ready for real reports yet.** Sign-in with Microsoft and the audit log
  exist, but roles, a hospital-managed host and a security review do not;
  see [DEPLOYMENT.md](DEPLOYMENT.md).
