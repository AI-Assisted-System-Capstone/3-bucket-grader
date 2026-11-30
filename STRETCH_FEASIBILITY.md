# Stretch goal: finding safety events nobody reported

**Question.** Could the system scan clinical notes (not incident reports) for
safety events that were never reported, and draft a MIDAS-style summary of
each for a person to review?

**Short answer.** Feasible as a research pilot on public, credentialed note
data, with the parts we already built reused for retrieval and triage. Not
feasible on the data we have today, and not something to run on real notes
without the hospital's IRB and privacy office. This page is a written
feasibility assessment, as the project plan asks for; nothing here was run on
clinical notes.

## Why it matters

Studies using chart-review trigger tools (for example the IHI Global Trigger
Tool) have repeatedly found that only a small share of adverse events are ever
written up as incident reports. Reports capture what staff notice and choose
to file; notes capture what happened to the patient.

## What we can reuse

| Built for incident reports | Reuse for notes |
|---|---|
| MiniLM embeddings + similar-report search | Embed note passages and find the closest past incident reports: a passage that reads like a known event type is a candidate. |
| Novelty score | Flag passages unlike anything reported before, for a second look. |
| Severity model (A–I) | Rank candidates by likely harm. Expect a drop: it learned incident-report language, not note language (see risks). |
| Contributing-factor and safety rules | Trigger phrases: "transferred to ICU", "naloxone given", "fall", "code called", "returned to OR". |
| Analyst app | Review queue for candidates, with a "Not an event" decision. |

## A pilot design

1. **Data.** MIMIC-IV-Note (de-identified discharge summaries and radiology
   reports, PhysioNet). Access needs a free credentialing course and a data
   use agreement per person. The n2c2 shared-task datasets are an alternative.
   Synthetic notes (e.g. Synthea) are too clean to test detection.
2. **Candidates.** Split notes into passages; keep passages that hit a trigger
   phrase or sit within a set distance of an incident report in embedding
   space.
3. **Ranking.** Severity score plus novelty; cap at a number a reviewer can read
   per day.
4. **Drafting.** For each candidate, draft a short MIDAS-style summary (what
   happened, location, possible harm grade, the source sentences quoted) for
   a person to accept or reject. Drafting could use a language model that runs
   locally; every draft keeps the quoted source text so the reviewer checks
   facts, not prose.
5. **Measure.** Two people label a few hundred candidates as event / not
   event; report precision of the top N and how many events the triggers alone
   would have found.

## Risks and limits

- **Language shift.** Notes are long, abbreviated and written for care, not for
  reporting. The severity model's numbers will not carry over; it would need
  relabelled note data.
- **Base rate.** Most notes contain no event, so precision will be low and
  reviewer time is the real cost.
- **Privacy.** Real notes are PHI. Any hospital run needs IRB review,
  privacy-office approval and an on-premises setup (see DEPLOYMENT.md).
- **Liability and culture.** Surfacing unreported events touches staff trust
  and reporting culture; the hospital's safety leadership has to own how
  findings are used.
- **Labels.** There is no ground truth of "all events that happened"; recall
  can only be estimated against a trigger-tool chart review.

## Effort

Roughly one semester for two students after credentialing: two to three weeks
for access and setup, four weeks for the candidate pipeline on MIMIC, four
weeks for labelling and evaluation, two weeks for the write-up.
