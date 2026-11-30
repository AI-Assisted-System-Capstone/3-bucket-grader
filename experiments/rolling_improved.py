"""
Rolling evaluation of the improved word-counting settings against production.

experiments/improve_sensitivity.py found that adding letter chunks
(character 3-5-grams) and C=4 caught more harmed patients on Jun-Sep. That was
four months; this reruns both models through rolling_evaluation.run_rolling()
(every month Mar-Oct, each scored by a model that never saw it) and pairs them
on the same serious cases with compare_models().

It also answers the grade G question from the README: how many grade G
(permanent harm) reports are flagged for review but not labelled `serious`,
and what those reports say. The row-level list goes to a gitignored CSV.

    python3 -m experiments.rolling_improved

Writes experiments/rolling_improved_results.json (aggregates only) and
severity_model/rolling_grade_g_not_serious.csv (row-level, gitignored).
"""

import json
from collections import Counter

from sklearn.linear_model import LogisticRegression

from data_pipeline import load_dataset
from experiments.improve_sensitivity import WORD_CHAR
from rolling_evaluation import compare_models, print_comparison, run_rolling, summarize
from severity_model import OUT_DIR

OUT = "./experiments/rolling_improved_results.json"
G_CSV = f"{OUT_DIR}/rolling_grade_g_not_serious.csv"


def fit_improved(train_df):
    """Production shape with letter chunks added and C=4."""
    features = WORD_CHAR()
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", n_jobs=-1)
    clf.fit(features.fit_transform(train_df["text"]), train_df["full_label"])
    return features, clf


def grade_g_review(oof):
    g = oof[oof["grade"].astype(str).str.startswith("G")]
    flagged_not_serious = g[g["flagged"] & (g["bucket_pred"] != "serious")]
    return {
        "grade_g_reports": len(g),
        "flagged": int(g["flagged"].sum()),
        "labelled_serious": int((g["bucket_pred"] == "serious").sum()),
        "flagged_but_not_labelled_serious": len(flagged_not_serious),
        "predicted_grade_when_not_serious": dict(Counter(flagged_not_serious["grade_pred"].astype(str))),
    }, flagged_not_serious


def main():
    df = load_dataset()
    print("Production model:")
    oof_a, folds_a = run_rolling(df=df)
    print("Improved settings (word + letter chunks, C=4):")
    oof_b, folds_b = run_rolling(fit_fn=fit_improved, df=df)

    cmp = compare_models(oof_a, oof_b)
    print_comparison("production vs improved", cmp)

    g_a, rows_a = grade_g_review(oof_a)
    g_b, _ = grade_g_review(oof_b)
    print("\nGrade G, production:", g_a)
    print("Grade G, improved:  ", g_b)

    pooled = lambda oof, folds: summarize(oof, folds)["pooled"]
    results = {
        "variant": "word + char_wb 3-5-grams, C=4 (experiments/improve_sensitivity.py)",
        "comparison": cmp,
        "pooled_production": pooled(oof_a, folds_a),
        "pooled_improved": pooled(oof_b, folds_b),
        "grade_g_production": g_a,
        "grade_g_improved": g_b,
    }
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2, default=float)
    rows_a[["event_no", "event_month", "grade_pred", "bucket_pred", "triage", "text"]].sort_values(
        "event_month").to_csv(G_CSV, index=False)
    print(f"\nSaved {OUT} and {G_CSV} ({len(rows_a)} rows).")


if __name__ == "__main__":
    main()
