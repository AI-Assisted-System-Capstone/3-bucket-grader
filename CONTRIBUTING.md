# Developing this project

Repository layout, development setup, tests and the rules that keep the
results valid. For an overview, see [README.md](README.md).

## Repository layout

```
data_pipeline.py            loads data, drops post-review fields, builds the model input,
                            date split (Jan–Aug train / Sep validation / Oct test), labels
severity_model.py           word-counting model: TF-IDF + logistic regression on 10 grades,
                            cutoff and calibration set on September, evaluated on October
severity_model_extended.py  operating points, per-day recall, subgroup breakdowns, comparisons
rolling_evaluation.py       month-by-month retraining to score 303 serious cases
predict.py                  scores a CSV/parquet of reports with a saved model
distilbert_model.py         loads and scores a saved DistilBERT model
prefill_extra_fields.py     HPI Designation classifier (pre-fill helper)
sponsor_eval.py             aggregate-only evaluation on real labelled reports (EVALUATION_CONTAINER.md)
severity_model/             evaluation JSONs and config (committed); trained .joblib files (not committed)
distilbert_results/         DistilBERT result JSONs
tests/                      checks for the safety-critical pieces (no dataset needed)
experiments/                one-off and superseded experiments (experiments/README.md)
analyst_app/                FastAPI + React analyst app (analyst_app/README.md)
packaging/                  builds the release zip (package_for_sponsor.py) and its setup guide
docker/, Dockerfile*        containers: the whole app (docker compose) and the evaluation container
cloudrun/, space/           hosted demo on Google Cloud Run or a Hugging Face Space (synthetic data only)
start_app.sh                one-command setup and start of the app
data/                       the dataset goes here (ignored by git)
```

## Setup

`./start_app.sh` creates the Python environment (`.venv/`) and installs
everything, including the app. To set up by hand instead:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r analyst_app/requirements.txt
```

`requirements.txt` pins the versions the results were produced with.
scikit-learn is pinned exactly, because saved `.joblib` files must be loaded
with the version that wrote them.

Put the dataset at `data/LOCAL_ONLY_student_facing_candidate.parquet` (or set
`SEVERITY_DATA_PATH`), then:

```bash
python3 severity_model.py            # train, evaluate and save the word-counting model
python3 severity_model_extended.py   # extended evaluation
python3 rolling_evaluation.py        # month-by-month evaluation of serious cases (a few minutes)
python3 prefill_extra_fields.py      # HPI Designation classifier
```

Experiments run as modules from the repository root, for example
`python3 -m experiments.error_analysis`, which lists the harmed October
reports the saved model does not flag. To train DistilBERT (GPU recommended):

```bash
python3 -m experiments.finetune_distilbert --target grade --max-length 256
```

This writes `distilbert_output/grade_len256/final/`, which `predict.py
--model distilbert` and the analyst app use when present.

## Tests

```bash
python3 -m pytest                      # model and pipeline checks, no dataset needed
analyst_app/run_tests.sh               # analyst app backend
cd analyst_app/frontend && npm test    # analyst app web pages
```

`tests/` covers the excluded-column check (including that post-review
columns in an input file do not change scores), `Event No.` split decoding,
the grade-to-bucket mapping, bucket probabilities summing to 1 (including a
model missing a grade and shuffled class order), a save → load → score round
trip through `predict.py`, DistilBERT loading with a tiny random model, the
rolling folds (each trains only on earlier months; no report is tested
twice; the last fold is the production split) and the aggregate-only
evaluation output. One test runs against the trained `severity_model/` when
it exists and is skipped otherwise.

## Rules

These protect the results. Breaking one rarely causes an error; it quietly
makes the numbers wrong.

1. **Never use post-review fields as model input.** `manager_comments`,
   `unit_actions_taken`, `shareable_lessons`, `HPI Designation`,
   `Analyst-Report Type` and `Level of Invet` are written after review and
   leak the answer. `data_pipeline.EXCLUDED_COLUMNS` enforces this and must
   not be weakened.
2. **Keep the date split.** Train on January–August, tune on September, test
   on October. No random splits.
3. **Never tune on October.** Cutoffs, calibration and model choices are made
   on September or with the rolling folds; October is scored once.
4. **Never commit data.** No parquet, CSV, Excel, database, report text or
   `.joblib` files, and no secrets (`analyst_app/.env.auth`). `.gitignore`
   covers these; do not force-add around it.
5. **Numbers in the docs come from the JSON files.** After retraining,
   regenerate the JSON and update every table that quotes it (README.md,
   PIPELINE.md).
6. **Run the tests before merging.**
7. **One branch per change, merged by pull request,** with small commits
   whose messages say what changed and why, and no tool-generated
   attribution lines or trailers.
8. **Keep the docs current.** A new script goes into the layout above and,
   if it changes how the project is run, into README.md.

## Building the release zip

```bash
python3 packaging/package_for_sponsor.py
```

This writes `release/3-bucket-grader-<date>-<commit>.zip` with every tracked
file, the trained model (run `severity_model.py` first) and
`packaging/START_HERE.md` as the setup guide. Data files, databases and
secrets are left out, and the finished zip is checked again before the
script reports success. `--without-model` builds it without the trained
model, in which case the app needs the dataset to train it on first start.
