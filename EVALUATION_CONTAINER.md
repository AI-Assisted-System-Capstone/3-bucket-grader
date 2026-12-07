# Evaluating the model on real reports (evaluation container)

The evaluation container grades labelled MIDAS reports with the severity
model and writes **one JSON file of aggregate results**. It sends nothing
anywhere and is meant to run with networking turned off, so the reports stay
inside the hospital and only the reviewed results file leaves it.

## Requirements

- Docker (Docker Desktop on a workstation is enough).
- A MIDAS export as `.xlsx`, `.csv` or `.parquet`, with the usual column names.
  It must include `event_comments` (the narrative) and
  `Significance (PSRS Harm score)` (the analyst's grade). Other intake columns
  (location, service, medications, age) are used when present.

## Running it

With the image built (below) or loaded from a file
(`docker load < severity-eval.tar.gz`):

```bash
mkdir -p out
docker run --rm --network none \
  -v /path/to/export.xlsx:/in/export.xlsx:ro \
  -v "$PWD/out":/out \
  severity-eval /in/export.xlsx -o /out/results.json
```

`out/results.json` is plain text and should be read before it is shared.

The same script runs without Docker:
`python3 sponsor_eval.py export.xlsx -o results.json`.

## What the results file contains

Counts and rates only:

- reports scored and reports harmed (grade E–I);
- of the harmed reports, how many the model flags for review at its fixed
  cutoff (sensitivity), the flag rate, precision, and the share of unharmed
  reports flagged;
- sensitivity at 96% specificity (comparable with the hospital model's
  reported 95.2%) and AUROC;
- letter-grade accuracy and a true-by-predicted grade table;
- the serious tier (G–I): how many were flagged and how many labelled serious;
- the same headline numbers by month.

Not included: narrative text, event numbers, names, or dates finer than a
month. **Any count below 11 is shown as `"<11"`**, and a rate is withheld when
it would reveal such a count.

Only intake fields reach the model. The PSRS grade is read only to score the
predictions; review-time fields (manager comments, unit actions, Report Type)
are never used.

## Building the image

```bash
python3 severity_model.py                         # creates severity_model/*.joblib
docker build -f Dockerfile.sponsor -t severity-eval .
docker save severity-eval | gzip > severity-eval.tar.gz   # to hand it over as a file
```

The image holds the code and the four model files only (the `vectorizer`,
`model` and `calibrator` joblib files and `config.json`); the CSV files in
`severity_model/`, which contain report text, are never copied.

`sponsor_eval.py` is covered by `tests/test_sponsor_eval.py` and was run on
the synthetic October export. The Dockerfiles have not yet been built and
tested with Docker.

## The whole app in Docker

`docker compose up` builds and starts the analyst app at
http://127.0.0.1:8000 (reachable from this computer only). The dataset must be
in `data/` first: the first start trains the severity model and downloads the
MiniLM text model into a volume; later starts are offline. To turn on sign-in,
uncomment the `env_file: analyst_app/.env.auth` line in `docker-compose.yml`
(see [SIGN_IN.md](SIGN_IN.md)); `.env` files are never copied into the image.
