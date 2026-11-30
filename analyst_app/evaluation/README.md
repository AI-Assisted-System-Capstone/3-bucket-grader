# How good are the "similar reports"?

A first measured score for the similar-reports panel (the README task "Check
how good the similar reports are").

## Method

- 20 reports picked at random (seed 7) from the October 2024 reports in the
  demo workspace (`./start_app.sh --demo`, 1,300 reports Aug–Oct).
- For each, the 5 similar reports the app returns (MiniLM embeddings, earlier
  reports from the past year only), exactly as the report page shows them.
- Each of the 100 pairs was marked **related** if both reports describe the
  same kind of failure (for example both are hemolyzed specimens, both are
  weight-entry errors, both are laterality mismatches on a consent form), and
  **not related** if they only share a unit, a service or general wording.
- Labels are in [`similar_reports_labels.csv`](similar_reports_labels.csv)
  (report IDs only, no text). They are one reader's first pass: a second team
  member should go through them and change any they disagree with, then rerun
  the numbers.

## Results

| Measure | Value |
|---|---|
| Precision@5 (share of the 5 suggestions that are related) | **0.44** |
| Precision@1 (top suggestion related) | 0.50 |
| Reports with at least one related report in the top 5 | 15 of 20 (75%) |
| nDCG@5 | 0.65 |

Related share by similarity score (all 100 pairs):

| Similarity | Pairs | Related |
|---|---|---|
| ≥ 0.80 ("Very similar" in the app) | 8 | 100% |
| ≥ 0.75 | 22 | 64% |
| ≥ 0.70 ("Similar" and above) | 46 | 57% |
| ≥ 0.60 | 96 | 44% |

## What this says

- Short, specific events match well: hemolyzed specimens (5 of 5), weight
  entered in the wrong unit (4 of 5), laterality on consent forms, equipment
  failing in the OR, privacy slips with patient details.
- Events described by circumstance rather than failure match poorly: a
  staffing gap, a missing suction catheter, absent site marking and an imaging
  system outage each got 0 of 5. Their matches share setting words ("pre-op",
  "transport", "routine") instead of the failure.
- The app's wording is consistent with this: "Very similar" (≥ 0.80) was always
  right; below 0.70 a match is closer to a coin flip, which is why the app
  shows the reasons each report matched so a reviewer can judge quickly.

## Next steps

- Second labeler, then report agreement between the two.
- Try re-ranking the top 25 by the structured reasons (same event type, shared
  contributing factors, same medication) and relabel the new top 5; and try a
  clinical embedding model if one can be cached offline. Compare both against
  the 0.44 here on the same 20 reports.
