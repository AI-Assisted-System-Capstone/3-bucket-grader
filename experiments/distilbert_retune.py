"""
Re-tune the adopted DistilBERT model's review cutoff on September only.

The saved cutoff caught 95% of September's harmed patients and then 94.8% of
October's, just under the goal. In the word-counting model's rolling folds
(Mar-Sep, see severity_model/rolling_evaluation.json) a cutoff set for 95% on
one month caught 94.75% the next month on average and fell short in 5 of 7
months. So the cutoff is now set for 96% on September: a one-point margin
chosen from those earlier months, without looking at October.

October is scored once, after the cutoff is frozen, and only reported.

    python3 -m experiments.distilbert_retune

Updates distilbert_output/grade_len256/final/config.json (the old cutoff is
kept as cutoff_raw_triage_95) and writes
distilbert_results/grade_len256_september_retune.json.
"""

import json
import os

import numpy as np

from data_pipeline import FULL_LABELS, build_input_text, train_val_test
from distilbert_model import load_distilbert
from severity_model import pick_cutoff_for_recall, triage_score
from severity_model_extended import SPONSOR_SPECIFICITY, cutoff_for_specificity

MODEL_DIR = "./distilbert_output/grade_len256/final"
OUT = "./distilbert_results/grade_len256_september_retune.json"
TARGET_RECALL = 0.96

SERIOUS = {i for i, g in enumerate(FULL_LABELS) if g[0] in "GHI"}


def scores_for(model, df):
    proba = model.predict_proba(df["text"].tolist())
    return proba, triage_score(proba, model.classes_)


def month_summary(df, proba, triage, cutoff):
    hurt = df["hurt_label"].to_numpy().astype(bool)
    flagged = triage >= cutoff
    serious = df["full_label"].isin(SERIOUS).to_numpy()
    spec_cut = cutoff_for_specificity(hurt.astype(int), triage, SPONSOR_SPECIFICITY)
    return {
        "reports": int(len(df)),
        "harmed": int(hurt.sum()),
        "harmed_caught": int((flagged & hurt).sum()),
        "recall": float((flagged & hurt).sum() / hurt.sum()),
        "precision": float((flagged & hurt).sum() / max(flagged.sum(), 1)),
        "flag_rate": float(flagged.mean()),
        "serious": int(serious.sum()),
        "serious_missed": int((serious & ~flagged).sum()),
        "sensitivity_at_96pct_specificity": float(((triage >= spec_cut) & hurt).sum() / hurt.sum()),
        "letter_grade_accuracy": float((proba.argmax(axis=1) == df["full_label"].to_numpy()).mean()),
    }


def main():
    import torch

    model = load_distilbert(MODEL_DIR)
    if torch.backends.mps.is_available():
        model.network.to("mps")
    elif torch.cuda.is_available():
        model.network.to("cuda")
    _, val_df, test_df = train_val_test()
    for df in (val_df, test_df):
        df["text"] = df["text"].astype(str)

    print(f"Scoring September ({len(val_df):,} reports)...")
    val_proba, val_triage = scores_for(model, val_df)
    old_cutoff = model.cutoff
    new_cutoff = pick_cutoff_for_recall(val_df["hurt_label"].to_numpy(), val_triage, TARGET_RECALL)
    print(f"Cutoff: {old_cutoff:.4f} (95% on Sept) -> {new_cutoff:.4f} ({TARGET_RECALL:.0%} on Sept)")

    print(f"Scoring October ({len(test_df):,} reports), once, with the frozen cutoff...")
    test_proba, test_triage = scores_for(model, test_df)

    results = {
        "target_recall_on_september": TARGET_RECALL,
        "cutoff_95": old_cutoff,
        "cutoff_96": new_cutoff,
        "september_at_new_cutoff": month_summary(val_df, val_proba, val_triage, new_cutoff),
        "october_at_old_cutoff": month_summary(test_df, test_proba, test_triage, old_cutoff),
        "october_at_new_cutoff": month_summary(test_df, test_proba, test_triage, new_cutoff),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)

    cfg_path = os.path.join(MODEL_DIR, "config.json")
    cfg = json.load(open(cfg_path))
    cfg.update(cutoff_raw_triage=new_cutoff, cutoff_raw_triage_95=old_cutoff, target_recall=TARGET_RECALL,
               cutoff_set_on="2024-09 only")
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
