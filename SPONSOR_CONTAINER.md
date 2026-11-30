# Running our model on your data (sponsor container)

This container grades your own labelled MIDAS reports with our severity model
and writes **one JSON file of aggregate results**. It never sends anything
anywhere: run it with networking turned off. You review the file and send it
back to us; the reports themselves stay inside the hospital.

## What you need

- Docker (Docker Desktop on a workstation is fine).
- A MIDAS export as `.xlsx`, `.csv` or `.parquet`, with the usual column names.
  It must include `event_comments` (the narrative) and
  `Significance (PSRS Harm score)` (the analyst's grade). Other intake columns
  (location, service, medications, age) are used if present.

## One command

We send you the image (or you build it from this repo, below). Then:

```bash
mkdir -p out
docker run --rm --network none \
  -v /path/to/export.xlsx:/in/export.xlsx:ro \
  -v "$PWD/out":/out \
  severity-eval /in/export.xlsx -o /out/results.json
```

`out/results.json` is what comes back to us. Open it first; it is plain text.

## What is in the results file, and what is not

In it, counts and rates only:

- how many reports were scored, how many were harmed (grade E–I);
- of the harmed reports, how many our model flags for review at our fixed
  cutoff (sensitivity), the flag rate, precision, and the share of unharmed
  reports flagged;
- sensitivity at 96% specificity (to compare with your 95.2%) and AUROC;
- letter-grade accuracy and a true-by-predicted grade table;
- the serious tier (G–I): how many were flagged and labelled serious;
- the same headline numbers by month.

Not in it: no narrative text, no event numbers, no names, no dates finer than a
month. **Any count below 11 is shown as `"<11"`**, and a rate is withheld when
it would reveal such a count.

Only intake fields reach the model. The PSRS grade is read only to score the
predictions, and the review-time fields (manager comments, unit actions,
Report Type) are never used.

## Building the image (our side)

```bash
python3 severity_model.py                         # creates severity_model/*.joblib
docker build -f Dockerfile.sponsor -t severity-eval .
docker save severity-eval | gzip > severity-eval.tar.gz   # to send it
```

The image holds the code and the four model files only (`vectorizer`, `model`,
`calibrator` joblibs and `config.json`); the CSVs in `severity_model/`, which
contain report text, are never copied. The same script runs without Docker:
`python3 sponsor_eval.py export.xlsx -o results.json`.

Status: `sponsor_eval.py` is tested (`tests/test_sponsor_eval.py`, and a run on
the October demo export). The Dockerfiles were written on a machine without
Docker, so the first `docker build` still needs to be done by someone with
Docker installed.

## The whole app in Docker

`docker compose up` builds and starts the analyst app at
http://127.0.0.1:8000 (bound to this computer only). Put the dataset in
`data/` first; the first start trains the severity model and downloads the
MiniLM text model into a volume, later starts are offline.
