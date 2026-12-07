# Analyst app

A local web app (FastAPI backend, React/TypeScript frontend) that ranks MIDAS
patient-safety reports for review and shows, for each report, the suggested
severity grade and why, the event type, similar earlier reports, recurring
themes and trends, and medication patterns. Reviewers record their own grade
and event type, kept separate from the AI's suggestions. The pages are
described in the main [README](../README.md#the-analyst-app).

All inference runs locally: no report text is sent to an outside service. The
only downloads are software packages and the public MiniLM text model, on the
first run.

## Running

From the repository root, `./start_app.sh` sets everything up and starts the
app at http://127.0.0.1:8000 (`--demo` also loads 1,300 sample reports). It
calls `analyst_app/run_app.sh`, which serves the built pages and the API on
the loopback address only, with access logs off, offline model flags set and
a restrictive file mask. Use one server process.

By hand, from this folder:

```bash
../.venv/bin/python -m pip install -r requirements.txt   # once, into the shared environment
(cd frontend && npm ci && npm run build)                 # after any change to frontend/
MIDAS_PYTHON=../.venv/bin/python ./run_app.sh
```

For frontend development, run the API as above and `cd frontend && npm run
dev`; Vite serves the pages with live reload and passes API requests through.

### Loading reports

- **Upload** a MIDAS Excel export (`.xlsx`) on the Overview page: headers in
  the first row of the first sheet, at most 500 reports and 8 MB per file.
  `Event No.`, `Event Date` and `Event Comments` (or `event_comments`) are
  required. Only intake fields are read; grades, event types and review
  fields in the file are ignored. Repeated identical reports share one
  record; conflicting records with the same ID are reported by row.
- **Bulk load** many reports at once (a first backfill, or a hosted demo):
  `bulk_load.py` uses the same import checks and models, in large batches,
  straight into the database. See `python bulk_load.py --help`.
- **Demo data:** `../start_app.sh --demo` builds three exports from the
  synthetic dataset (500 August, 500 September, 300 October 2024 reports) and
  uploads them oldest first (`load_demo.py`).
- **Fixture mode** (`MIDAS_FIXTURE_MODE=true`, with `python -m backend.seed
  --fixture-mode` on an empty database) shows made-up classifier outputs,
  clearly labelled, for interface testing without trained models.

Upload oldest first, so similar reports and the novelty flag have history to
compare against.

## Architecture

```mermaid
flowchart TD
    A[Report] --> B[Saved in SQLite]
    B --> C[Background analysis]
    C --> D[Severity model]
    C --> E[Event-type model]
    C --> F[MiniLM embedding]
    F --> G[Similar earlier reports]
    F --> H[Themes and trends]
    D --> I[AI suggestions]
    E --> I
    G --> I
    H --> I
    I --> J[Review pages]
    J --> K[Reviewer decision and audit entry]
```

| Module | Role |
|---|---|
| `backend/app.py` | API routes, security headers, serving the pages |
| `backend/auth.py` | Optional sign-in with Microsoft (OpenID Connect); who is acting, for the audit log ([SIGN_IN.md](../SIGN_IN.md)) |
| `backend/batches.py` | Excel import, review priority |
| `backend/inference.py` | Severity (word-counting or DistilBERT) and event-type model adapters |
| `backend/patterns.py` | Embeddings, similar reports, themes, trends, novelty |
| `backend/theme_labels.py` | Readable theme names and safety areas |
| `backend/explain.py` | Keyword rules: contributing factors, match reasons, death and cardiac-arrest rule |
| `backend/insights.py`, `dashboard.py` | Theme trends, medication table, overview figures |
| `backend/services.py` | Analysis jobs, automatic theme regrouping |
| `backend/storage.py` | SQLite storage and the audit log |
| `backend/contracts.py` | Request and response schemas |
| `frontend/src/` | Web pages (`main.tsx` holds most of them) |
| `integrations/severity_inference.py` | Standalone severity inference module (`load_model`, `predict_event`, `predict_batch`) |
| `src/` | Command-line pattern report (below) |

Saving a report comes first; analysis runs afterwards, and each model can
fail on its own without stopping the others (the page then shows that part
as unavailable). Severity never receives event-type output. Analyst decisions
and audit entries are append-only; re-analysis replaces only the latest AI
suggestion. Database tables: events, ai_results, event_embeddings,
similar_events, themes, event_themes, trend_results, analyst_feedback,
import_batches, pattern_state, audit_log. Theme rebuilds replace themes,
memberships and trends in one transaction.

### Models

- **Severity:** the repository's word-counting model in `severity_model/`, or
  DistilBERT when `distilbert_output/grade_len256/final/` exists
  (`MIDAS_SEVERITY_MODEL` = `auto` / `distilbert` / `tfidf`). The
  word-counting model always supplies the "Why this score" words. The review
  flag uses the raw triage score against the saved cutoff, not 0.5 and not the
  calibrated probability. Model files are pickles that can run code: load only
  trusted files, with the scikit-learn version pinned in `requirements.txt`.
- **Event type:** the `11-buckets` model (`outputs/baseline/model_seed0.pt`),
  used when that repository sits next to this one. Only the 11-way event-type
  head is used; its harm head is not. It reads raw (unnormalized) MiniLM
  embeddings, as in training.
- **Text model:** `sentence-transformers/all-MiniLM-L6-v2`, cached locally on
  the first run and loaded offline afterwards.
  `MIDAS_EMBEDDING_BACKEND=lexical` swaps in a word-hashing stand-in for
  tests only; it is not suitable for judging similar reports.

### Model input

Only submission-time fields reach the models, in one string: `Unit: … .
Service: … . Age: … . Prescribed: … . Administered: … . ADR suspect
medication: … .` followed by a newline and the narrative, with missing parts
left out. Report ID, date, facility, event-type labels, the PSRS grade and
all review fields never enter it. Tests check the format against the training
code exactly.

## How similar reports, themes, trends and novelty work

- **Similar reports:** cosine similarity of MiniLM embeddings, over reports
  dated strictly before the report and within the past year
  (`MIDAS_SIMILAR_LOOKBACK_DAYS`), excluding itself; same-day reports are
  excluded because only a date is recorded. Search covers all stored reports.
  Similarity scores are not probabilities. Each match lists the reasons it
  matched (same medication, event type, location, service, shared factors,
  shared words).
- **Themes:** agglomerative average-linkage clustering on cosine distance
  (HDBSCAN is also supported but merged most reports into one theme on the
  synthetic data). Small clusters are dropped, and reports outside every
  cluster stay unassigned. A report joins every theme whose centre it is
  close enough to, so themes overlap and their counts must not be added up.
  Names use words distinctive to each theme and can be renamed; renames
  survive regrouping. New reports join existing themes as they arrive; a full
  regroup runs automatically after `MIDAS_AUTO_REGROUP_AFTER` new reports, or
  on request.
- **Trends:** the last complete Monday–Sunday week compared with the previous
  `MIDAS_BASELINE_WEEKS` complete weeks, missing weeks counted as zero. Score:
  `(current − baseline mean) / max(baseline sd, √baseline mean, 1)`. A theme
  is *emerging* when it has enough reports, rose by the minimum percentage and
  passes the score threshold; *watch* when only the first two hold. These are
  counts of reports, not causes or rates.
- **Novelty:** a report is a "new kind of event" when its closest report from
  the past year is less similar than the closest match of most reports
  (`MIDAS_NOVELTY_QUANTILE`, about 5% flagged). The cut-off is recomputed at
  each theme regroup, and a report is judged only once
  `MIDAS_NOVELTY_MIN_HISTORY` earlier reports exist.

## Configuration

Settings are environment variables, read at startup. Sign-in settings can also
go in `analyst_app/.env.auth`, which `run_app.sh` loads and git ignores.

| Variable | Default | Purpose |
|---|---|---|
| `MIDAS_DATABASE` | `local_state/midas.sqlite3` | Database file (`--demo` uses `local_state/demo.sqlite3`) |
| `MIDAS_FIXTURE_MODE` | `false` | Made-up classifier outputs, clearly labelled, for interface testing |
| `MIDAS_EMBEDDING_BACKEND` | `minilm` | `lexical` for tests only |
| `MIDAS_SEVERITY_MODEL` | `auto` | `auto`, `distilbert` or `tfidf` |
| `MIDAS_SEVERITY_REPO`, `MIDAS_SEVERITY_ARTIFACTS` | this repository, its `severity_model/` | Word-counting model location |
| `MIDAS_DISTILBERT_ARTIFACTS` | `distilbert_output/grade_len256/final` | DistilBERT model location |
| `MIDAS_EVENT_TYPE_REPO`, `MIDAS_EVENT_TYPE_ARTIFACTS` | `../11-buckets`, its `outputs/baseline` (if present) | Event-type model location |
| `MIDAS_TOP_N` | `5` | Similar reports stored per report |
| `MIDAS_SIMILAR_LOOKBACK_DAYS` | `365` | Window for similar reports and novelty |
| `MIDAS_NOVELTY_QUANTILE` | `0.05` | Share of reports flagged as new kinds of events |
| `MIDAS_NOVELTY_MIN_HISTORY` | `200` | Earlier reports needed before novelty is judged |
| `MIDAS_MEMBERSHIP_THRESHOLD` | `0.75` | Similarity needed to join a theme |
| `MIDAS_CLUSTER_METHOD` | `agglomerative` | Or `hdbscan` |
| `MIDAS_CLUSTER_DISTANCE` | `0.5` | Agglomerative distance threshold |
| `MIDAS_MINIMUM_CLUSTER_SIZE` | `3` | Smallest theme |
| `MIDAS_AUTO_REGROUP_AFTER` | `300` | New reports before themes regroup automatically (0 = off) |
| `MIDAS_MINIMUM_EVENT_COUNT` | `5` | Reports in the current week before a theme can be rising |
| `MIDAS_MINIMUM_PERCENT_INCREASE` | `50` | Rise over the usual week needed |
| `MIDAS_Z_SCORE_THRESHOLD` | `2` | Trend score needed |
| `MIDAS_BASELINE_WEEKS` | `8` | Weeks in the baseline |
| `MIDAS_MAX_PATTERN_EVENTS` | `10000` | Upper limit on reports clustered in one regroup |
| `MIDAS_OIDC_TENANT`, `MIDAS_OIDC_CLIENT_ID`, `MIDAS_OIDC_CLIENT_SECRET`, `MIDAS_OIDC_METADATA_URL`, `MIDAS_AUTH_BASE_URL`, `MIDAS_SESSION_SECRET`, `MIDAS_SESSION_HOURS` | empty; 8 hours | Sign-in with Microsoft ([SIGN_IN.md](../SIGN_IN.md)) |
| `MIDAS_PUBLIC_HOST`, `MIDAS_ACCESS_PASSWORD`, `MIDAS_DEMO_NOTICE`, `MIDAS_TUTORIAL_DIR`, `MIDAS_WARM_CACHE` | empty / off | Hosted demo: allowed host name, shared password, banner text, practice files, faster first page |

## API

The API is described by its OpenAPI schema at `/openapi.json`. URLs use
internal IDs, never source report IDs, and search text travels in request
bodies, not URLs. Main routes:

| Route | Purpose |
|---|---|
| `GET /api/health` | Model status, theme-rebuild status |
| `POST /api/batches`, `GET /api/batches[/{id}]` | Upload an Excel export; list uploads and their ranking |
| `GET /api/events`, `GET /api/events/{id}` | Report list (filters, pagination) and one report |
| `GET /api/events/{id}/similar`, `POST /api/search` | Similar reports; plain-language search |
| `POST /api/events/{id}/feedback` | Record a reviewer decision |
| `GET /api/patterns[/{id}]`, `POST /api/patterns/rebuild`, `POST /api/patterns/{id}/name` | Themes; regroup; rename |
| `GET /api/trends`, `GET /api/theme-trends` | Trend results and the weekly/monthly table |
| `GET /api/medications` | Medication table by department |
| `GET /api/dashboard` | Overview figures |
| `GET /api/me`, `GET /api/me/reviews?q=` | Signed-in reviewer, their reviews (searchable by title) and activity |

## Security and privacy

- Binds to the loopback address; cross-origin requests are refused; pages are
  sent with a strict content security policy and are never cached.
- Validation errors never echo submitted values, which could contain patient
  information.
- With sign-in on, every page and API call needs a signed-in session, and the
  audit log records who signed in, opened which report, saved which decision,
  uploaded what and renamed which theme. Audit entries hold internal IDs and
  the person's email only, never report text.
- Not yet in place for real reports: roles, encryption at rest, retention and
  deletion rules, a durable job queue and database migrations. See
  [DEPLOYMENT.md](../DEPLOYMENT.md).

## Known limits

- Analysis jobs run in the server process and are lost if it stops; a report
  left pending can be re-analysed. Trends refresh on analysis or regrouping,
  not on a new calendar week by themselves.
- Exact similarity search, SQLite JSON storage and full clustering are fine
  for tens of thousands of reports; larger volumes need a vector index and a
  server database (`storage.py` and `patterns.py` keep these behind small
  interfaces).
- MiniLM reads a limited number of tokens, and the intake prefix uses part of
  that budget, so the end of a very long narrative does not affect matching.
- Theme thresholds, names and alert levels have not been validated by safety
  reviewers. Similar-report quality was measured once
  ([evaluation/README.md](evaluation/README.md)).

## Tests

```bash
./run_tests.sh                       # backend: storage, import, models, themes, sign-in, hosting
cd frontend && npm test              # web pages
cd frontend && npx tsc --noEmit      # type check
```

Tests use only synthetic reports written for the tests. To also check the
adapters against the training code of both model repositories, set
`MIDAS_TEST_SEVERITY_REPO` and `MIDAS_TEST_EVENT_TYPE_REPO` to their paths;
otherwise those tests are skipped.

## Command-line pattern report

`src/` holds a standalone command-line version of the pattern analysis, with
no web app: themes, similar reports, novelty and weekly and monthly trends for
one export, written to `analyst_app/output/` (ignored by git).

```bash
./run_local.sh --input /path/to/midas_export.xlsx [--top-k 25] [--force-tfidf]
```

`--force-tfidf` runs fully offline with word counts instead of MiniLM;
`--allow-model-download` permits a one-time download of the MiniLM model.
Outputs include `pattern_reports.csv`, `retrieval_neighbors.csv`,
`cluster_names.json`, weekly and monthly trend tables, `pattern_metrics.json`
and a 2-D projection plot.
