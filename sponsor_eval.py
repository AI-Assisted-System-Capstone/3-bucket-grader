"""
Run the severity model on a hospital's own labelled reports and write
aggregate results only.

This is what the evaluation container runs (see EVALUATION_CONTAINER.md). It reads a
MIDAS export (.xlsx, .csv or .parquet) with the usual column names, grades every
report with the saved model, compares with the analyst's PSRS grade, and writes
one JSON file of counts and rates. Nothing in the output identifies a report:
no text, no event numbers, no dates finer than a month, and any count below
SMALL_CELL is replaced by "<11" (the usual small-cell suppression rule), so the
file can leave the hospital.

    python3 sponsor_eval.py export.xlsx -o results.json [--model tfidf|distilbert]

Only intake fields reach the model (data_pipeline.FEATURE_COLUMNS); the PSRS
grade is read only to score the predictions.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data_pipeline import BUCKET_MAP, DATE_COL, FULL_LABELS, HARM_COL, HURT_GRADES, TEXT_COL
from predict import MODELS, load_any_model, score_reports
from severity_model_extended import SPONSOR_SPECIFICITY, cutoff_for_specificity

SMALL_CELL = 11


def read_export(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        return pd.read_excel(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input type {ext!r}; expected .xlsx, .csv or .parquet")


def cell(n):
    """A count that is safe to send out: exact at SMALL_CELL or more, else '<11'."""
    n = int(n)
    return n if n == 0 or n >= SMALL_CELL else f"<{SMALL_CELL}"


def share(k, n):
    """A rate, withheld when either count is a small cell."""
    if n == 0:
        return None
    if 0 < k < SMALL_CELL or 0 < n - k < SMALL_CELL:
        return "suppressed (small cell)"
    return round(k / n, 4)


def evaluate(reports, scores, cutoff_label):
    grade = reports[HARM_COL].astype(str).str.strip()
    known = grade.isin(BUCKET_MAP)
    reports, scores, grade = reports[known.to_numpy()], scores[known.to_numpy()], grade[known]
    hurt = grade.isin(HURT_GRADES).to_numpy()
    flagged = scores["flagged"].to_numpy()
    triage = scores["triage_score_raw"].to_numpy()
    true_letter = grade.str.split("-").str[0].to_numpy()
    true_bucket = grade.map(BUCKET_MAP).to_numpy()

    out = {
        "reports_scored": cell(len(reports)),
        "reports_without_a_psrs_grade": cell(int((~known).sum())),
        "harmed_reports_E_to_I": cell(hurt.sum()),
        "triage": {
            "cutoff": cutoff_label,
            "harmed_caught": cell((flagged & hurt).sum()),
            "harmed_missed": cell((~flagged & hurt).sum()),
            "sensitivity": share((flagged & hurt).sum(), hurt.sum()),
            "flag_rate": share(flagged.sum(), len(flagged)),
            "precision": share((flagged & hurt).sum(), flagged.sum()),
            "unharmed_flagged": share((flagged & ~hurt).sum(), (~hurt).sum()),
        },
    }
    if hurt.any() and (~hurt).any():
        spec_cut = cutoff_for_specificity(hurt.astype(int), triage, SPONSOR_SPECIFICITY)
        out["at_sponsor_specificity"] = {
            "specificity_target": SPONSOR_SPECIFICITY,
            "sensitivity": share(((triage >= spec_cut) & hurt).sum(), hurt.sum()),
            "note": "cutoff chosen on this same data to match 96% specificity; compare with the sponsor's 95.2%",
        }
        out["auroc_harmed_vs_not"] = round(float(roc_auc_score(hurt, triage)), 4)

    pred_letter = scores["grade"].astype(str).str.split("-").str[0].to_numpy()
    out["letter_grade_exact_accuracy"] = share((pred_letter == true_letter).sum(), len(true_letter))
    out["serious_G_to_I"] = {
        "reports": cell((true_bucket == "serious").sum()),
        "flagged_for_review": cell(((true_bucket == "serious") & flagged).sum()),
        "labelled_serious": cell(((true_bucket == "serious") & (scores["bucket"].to_numpy() == "serious")).sum()),
    }
    letters = [g.split("-")[0] for g in FULL_LABELS]
    out["grade_confusion_true_by_predicted"] = {
        t: {p: cell(((true_letter == t) & (pred_letter == p)).sum()) for p in letters} for t in letters
    }
    if DATE_COL in reports.columns:
        month = pd.to_datetime(reports[DATE_COL], errors="coerce").dt.strftime("%Y-%m").to_numpy()
        out["by_month"] = {
            m: {
                "reports": cell((month == m).sum()),
                "harmed": cell(((month == m) & hurt).sum()),
                "sensitivity": share(((month == m) & hurt & flagged).sum(), ((month == m) & hurt).sum()),
            }
            for m in sorted(set(month) - {np.nan, "nan", None})
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate-only evaluation on the sponsor's labelled reports.")
    parser.add_argument("input", help="MIDAS export: .xlsx, .csv or .parquet")
    parser.add_argument("-o", "--output", required=True, help="where to write the JSON summary")
    parser.add_argument("--model", choices=MODELS, default="tfidf")
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args(argv)

    reports = read_export(args.input)
    for column in (TEXT_COL, HARM_COL):
        if column not in reports.columns:
            sys.exit(f"The export has no {column!r} column; nothing to evaluate.")
    model = load_any_model(args.model, args.model_dir)
    scores = score_reports(reports, model)
    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "model": args.model,
        "small_cell_rule": f"counts below {SMALL_CELL} are shown as '<{SMALL_CELL}'",
        **evaluate(reports, scores, f"production cutoff {model.cutoff:.4f} (set on September, 95% recall goal)"),
    }
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {args.output}: aggregate results for {summary['reports_scored']} reports. "
          f"Check it before sending: it should contain no report text or IDs.")


if __name__ == "__main__":
    main()
