"""Load many reports at once: a first backfill, or a hosted demo workspace.

Uploading through the app grades reports one at a time, which is fine for a
day's export but slow for tens of thousands. This script does the same work in
large batches, straight into the app's database:

1. reads the reports through the app's own Excel import (same checks as an
   upload), 500 at a time;
2. grades them with the app's severity and event-type models, in batches;
3. embeds them with MiniLM and stores each report's closest earlier reports
   from the past year;
4. builds themes, trends and the novelty cut-off (a normal theme update).

It can also write some reports out as daily MIDAS exports instead of loading
them, for the Guide page's "try an upload" step.

    python3 bulk_load.py --database local_state/hosted.sqlite3 \\
        --start 2024-09-01 --holdback 2024-10-25 --end 2024-10-31 \\
        --tutorial-dir local_state/tutorial_exports

Run it with the app stopped. Reads the dataset from the severity repo's
DATA_PATH (SEVERITY_DATA_PATH overrides).
"""

import argparse
import json
import sys
import time
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
sys.path.insert(1, str(APP.parent))

from backend.batches import MAX_REPORTS, read_workbook  # noqa: E402
from backend.config import Settings  # noqa: E402
from backend.contracts import AIResult, normalized_text, now  # noqa: E402
from backend.services import Services  # noqa: E402
from backend.storage import Database  # noqa: E402
from data_pipeline import DATA_PATH  # noqa: E402

BATCH = 256


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def to_excel(rows):
    buffer = BytesIO()
    rows.to_excel(buffer, index=False)
    return buffer.getvalue()


def parse(rows):
    """EventInput objects via the app's own import, MAX_REPORTS rows at a time."""
    events = []
    for start in range(0, len(rows), MAX_REPORTS):
        events += [event for _, event in read_workbook(to_excel(rows.iloc[start : start + MAX_REPORTS]))]
    return events


def write_tutorial(rows, folder, dates):
    folder.mkdir(parents=True, exist_ok=True)
    for day, group in rows.groupby(dates.loc[rows.index].dt.date):
        for part, start in enumerate(range(0, len(group), MAX_REPORTS)):
            name = f"MIDAS export {day.isoformat()}" + (f" part {part + 1}" if len(group) > MAX_REPORTS else "")
            (folder / f"{name}.xlsx").write_bytes(to_excel(group.iloc[start : start + MAX_REPORTS]))
    log(f"Wrote {len(list(folder.glob('*.xlsx')))} tutorial exports to {folder}")


def nearest_earlier(records, vectors, lookback_days, top_n):
    """Top matches from strictly earlier dates within the lookback, like CosineStore.search."""
    days = np.array([date.fromisoformat(r["event_date"]).toordinal() for r in records])
    out = []
    for start in range(0, len(records), 1000):
        rows = slice(start, start + 1000)
        sims = vectors[rows] @ vectors.T
        ok = (days[None, :] < days[rows, None]) & (days[None, :] >= days[rows, None] - lookback_days)
        sims = np.where(ok, sims, -np.inf)
        best = np.argsort(-sims, axis=1, kind="stable")[:, :top_n]
        for i, cols in zip(range(start, min(start + 1000, len(records))), best):
            out.append(
                [
                    dict(
                        event_id=records[j]["id"],
                        source_event_id=records[j]["event_id"],
                        similarity=float(np.clip(sims[i - start, j], -1, 1)),
                        location_name=records[j]["location_name"],
                        event_date=records[j]["event_date"],
                    )
                    for j in cols
                    if np.isfinite(sims[i - start, j])
                ]
            )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--database", required=True)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--holdback", type=date.fromisoformat, help="first date kept out as tutorial exports")
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--tutorial-dir", type=Path)
    parser.add_argument("--data", default=DATA_PATH)
    args = parser.parse_args(argv)

    settings = Settings.from_env().model_copy(update={"database": args.database})
    df = pd.read_parquet(args.data)
    dates = pd.to_datetime(df["Event Date"], errors="coerce")
    usable = df["event_comments"].fillna("").str.strip().str.len() >= 10
    last_loaded = (args.holdback - timedelta(days=1)) if args.holdback else args.end
    load = df[usable & (dates.dt.date >= args.start) & (dates.dt.date <= last_loaded)]
    load = load.loc[dates.loc[load.index].sort_values(kind="stable").index]
    if args.holdback and args.tutorial_dir:
        held = df[usable & (dates.dt.date >= args.holdback) & (dates.dt.date <= args.end)]
        write_tutorial(held, args.tutorial_dir, dates)

    db = Database(settings.database)
    if db.all("events"):
        sys.exit(f"{settings.database} already has reports; use a new database file.")
    log(f"Reading {len(load):,} reports through the app's Excel import...")
    events = parse(load)
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        records = [db._insert_event(conn, event) for event in events]
    log(f"Stored {len(records):,} reports. Loading models...")

    services = Services(settings, db)
    if services.startup_errors:
        log(f"Model problems: {services.startup_errors}")
    versions = {name: getattr(services, name).version for name in ("severity", "event_type", "pattern")}

    log("Grading severity and event type...")
    severity, event_type, errors = [], [], {}
    for start in range(0, len(events), BATCH):
        chunk = events[start : start + BATCH]
        for name, sink in (("severity", severity), ("event_type", event_type)):
            try:
                sink += [r.model_dump(mode="json") for r in getattr(services, name).predict_batch(chunk)]
            except Exception as exc:  # keep going; the report shows the model as unavailable
                errors[name] = type(exc).__name__ + ": analysis unavailable"
                sink += [None] * len(chunk)
        if start // BATCH % 10 == 0:
            log(f"  {min(start + BATCH, len(events)):,} / {len(events):,}")

    log("Embedding reports with MiniLM...")
    encoder = services.pattern.encoder
    vectors = np.vstack(
        [encoder.encode([normalized_text(e) for e in events[s : s + 512]]) for s in range(0, len(events), 512)]
    )
    stamp = now()
    with db.connect() as conn:
        conn.executemany(
            "INSERT INTO event_embeddings(id, payload) VALUES(?, ?)",
            [
                (r["id"], json.dumps(dict(event_id=r["id"], vector=v.tolist(),
                                                     model_version=services.pattern.version, created_at=stamp)))
                for r, v in zip(records, vectors)
            ],
        )

    log("Finding each report's closest earlier reports...")
    matches = nearest_earlier(records, vectors, settings.similar_lookback_days, settings.top_n)
    rows_ai, rows_similar = [], []
    for record, sev, typ, similar in zip(records, severity, event_type, matches):
        failed = {k: v for k, v in errors.items() if (sev if k == "severity" else typ) is None}
        result = AIResult(
            event_id=record["id"], severity=sev, event_type=typ, similar_events=similar,
            model_versions=versions, errors=failed,
            status="complete" if not failed else ("failed" if len(failed) == 2 else "partial"),
        ).model_dump(mode="json")
        rows_ai.append((record["id"], json.dumps(result)))
        rows_similar.append((record["id"], json.dumps(dict(
            event_id=record["id"], matches=similar, novelty=None,
            model_version=services.pattern.version, created_at=stamp))))
    with db.connect() as conn:
        conn.executemany("INSERT INTO ai_results(id, payload) VALUES(?, ?)", rows_ai)
        conn.executemany("INSERT INTO similar_events(id, payload) VALUES(?, ?)", rows_similar)

    log("Building themes, trends and the novelty cut-off (a normal theme update)...")
    services.pattern.refresh()
    services.rebuild()
    log(f"Done: {services.rebuild_status}")
    services.refresh_summaries()
    log(f"Loaded {len(records):,} reports into {settings.database}.")


if __name__ == "__main__":
    main()
