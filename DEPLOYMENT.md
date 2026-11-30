# Where the app and the reports would live

Real MIDAS reports are protected health information (PHI). That one fact
decides most of this page: the reports, the database built from them and the
app that shows them must sit somewhere the hospital already trusts with PHI,
under its HIPAA policies. A student-owned cloud account or a free hosting
service is not that place, however it is configured.

## Recommendation

**Run the app inside the hospital, on a server or virtual machine the
hospital's IT team manages, with reports loaded from MIDAS exports.** Nothing
leaves the hospital network.

- The app already runs fully offline: the severity model, the event-type
  model and the MiniLM text model are local files; no report text is sent to
  any outside service.
- One container (`docker compose up`, see SPONSOR_CONTAINER.md) holds the app;
  IT gives it a host, disk and a hospital URL.
- It needs no GPU. On a laptop CPU the word-counting model grades a report in
  milliseconds and the text model embeds one in well under a second.

If the hospital prefers its cloud, the same container runs in the
hospital's own cloud account (Azure, AWS or Google Cloud), using services
covered by the hospital's Business Associate Agreement (BAA) with that
provider, inside its private network. That is the hospital's account and
BAA, not ours.

## Where the reports are stored

| Now (prototype) | In the hospital |
|---|---|
| SQLite file on the analyst's computer (`analyst_app/local_state/`) | Hospital-managed PostgreSQL (the code's storage layer is one class, `backend/storage.py`, written to be swapped; pgvector can replace the in-memory similarity search, `CosineStore`) |
| Reports enter by uploading the MIDAS Excel export | Same upload to start; later a scheduled export or a MIDAS interface the hospital already uses, read-only |
| Backups: none | The hospital's standard encrypted backups |

Only intake fields are stored and used: narrative, dates, location, service,
age, medication fields. Review-time fields in the export (manager comments,
unit actions) are dropped at upload.

## What has to be added before real reports go in

| Need | Status |
|---|---|
| Sign-in through the hospital's single sign-on, with roles (analyst, manager, admin) | Not built. The app has no logins; it is a one-person local prototype. |
| Audit log of who viewed and changed what | Partly: uploads, analyses, decisions and theme renames are logged (`audit_log` table), without user names because there are no users yet. Page views are not logged. |
| Encryption in transit (HTTPS) and at rest | Provided by the hospital's server/proxy and disk encryption. |
| Data minimisation | Done: intake fields only. |
| Model versioning | Done: every AI result stores the model versions that produced it. |
| Separate test and real data | Done for development (synthetic data only); keep a separate instance for testing. |
| Retention and deletion rules | Hospital policy decides; the app needs a delete function. |
| Security review by hospital IT | Not started. |

## Before that: testing with the sponsor

The sponsor said it has no hosting preference yet. Until IT is involved:

1. **Sponsor container (ready):** the hospital runs `sponsor_eval.py` in a
   container on its own reports and sends back aggregate numbers only (counts
   under 11 suppressed). This answers "does it work on real data?" without
   moving any PHI.
2. **Demo on synthetic data only:** the app with the 80,000 synthetic reports
   can run on any team laptop for a walkthrough. It must never hold real
   reports.

## Costs and benefits

- **Running cost:** one modest server or VM (4 CPU cores, 16 GB memory, 50 GB
  disk) is enough for tens of thousands of reports a year; no GPU, no
  per-report fees, no outside AI service.
- **Analyst time:** on the October test month the model flags 16.1% of
  reports for review and those contain 96.0% of harmed patients. Reading the
  flagged reports first means most harm is reviewed after reading about a
  sixth of the reports, instead of finding it at a random point in the pile.
  The time saved per day is (reports per day) × (minutes per report) × the
  share an analyst would otherwise read before reaching the harmed ones; the
  sponsor's real volumes and reading times are needed to put a number on it.
- **Risk:** about 4% of harmed patients are not flagged at the default cutoff
  (see README, Known issues); the app is a way to order the queue, not a
  reason to skip reports.

## Questions for the sponsor and hospital IT

1. On-premises server or the hospital's cloud account?
2. Which single sign-on system, and who may see which units' reports?
3. Can MIDAS produce a scheduled export, or is a manual daily upload fine?
4. Who owns the server and patches it once the student team leaves?
