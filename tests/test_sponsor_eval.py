import json

import pandas as pd

from data_pipeline import HARM_COL
from sponsor_eval import cell, evaluate, share


def test_small_cells_are_suppressed():
    assert cell(0) == 0 and cell(5) == "<11" and cell(11) == 11
    assert share(3, 100) == "suppressed (small cell)"
    assert share(95, 100) == "suppressed (small cell)"  # the 5 misses would be revealed
    assert share(50, 100) == 0.5


def test_output_has_counts_only():
    grades = ["E-Harm-Temp (treated/intervened)"] * 30 + ["C-No Harm (no monitoring)"] * 70 + ["nan"] * 4
    reports = pd.DataFrame({HARM_COL: grades, "event_comments": ["secret narrative"] * 104,
                            "Event No.": [f"ID-{i}" for i in range(104)], "Event Date": "2024-10-03"})
    scores = pd.DataFrame({
        "grade": ["E-Harm-Temp (treated/intervened)"] * 28 + ["C-No Harm (no monitoring)"] * 76,
        "bucket": ["some"] * 28 + ["none"] * 76,
        "triage_score_raw": [0.9] * 28 + [0.1] * 76,
        "flagged": [True] * 28 + [False] * 76,
    })
    out = evaluate(reports, scores, "test cutoff")
    text = json.dumps(out)
    assert "secret" not in text and "ID-" not in text
    assert out["reports_scored"] == 100 and out["reports_without_a_psrs_grade"] == "<11"
    assert out["triage"]["harmed_caught"] == 28 and out["triage"]["harmed_missed"] == "<11"
    assert out["by_month"]["2024-10"]["reports"] == 100
