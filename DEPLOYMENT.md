# Where the app and the reports would live

Real MIDAS reports are protected health information (PHI). That one fact
decides most of this page: the reports, the database built from them and the
app that shows them must sit somewhere the hospital already trusts with PHI,
under its HIPAA policies. A personal cloud account or a free hosting
service is not such a place, however it is configured.

## Recommendation

**Run the app inside the hospital, on a server or virtual machine the
hospital's IT team manages, with reports loaded from MIDAS exports.** Nothing
leaves the hospital network.

- The app already runs fully offline: the severity model, the event-type
  model and the MiniLM text model are local files; no report text is sent to
  any outside service.
- One container (`docker compose up`, see [EVALUATION_CONTAINER.md](EVALUATION_CONTAINER.md)) holds the app;
  IT gives it a host, disk and a hospital URL.
- It needs no GPU. On a laptop CPU the word-counting model grades a report in
  milliseconds and the text model embeds one in well under a second.

If the hospital prefers its cloud, the same container runs in the
hospital's own cloud account (Azure, AWS or Google Cloud), using services
covered by the hospital's Business Associate Agreement (BAA) with that
provider, inside its private network.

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
| Sign-in through the hospital's single sign-on, with roles (analyst, manager, admin) | Partly: sign-in with Microsoft (OpenID Connect) is built, see [SIGN_IN.md](SIGN_IN.md); IT registers the app in the hospital's directory. Roles are not built yet, so limit who can sign in with Microsoft's "Assignment required". |
| Audit log of who viewed and changed what | Done when sign-in is on: sign-ins, sign-outs, reports opened, decisions, uploads and theme renames are logged with the person's email (`audit_log` table). Each person sees their own on the Profile page; an admin-wide audit page waits for roles. |
| Encryption in transit (HTTPS) and at rest | Provided by the hospital's server/proxy and disk encryption. |
| Data minimisation | Done: intake fields only. |
| Model versioning | Done: every AI result stores the model versions that produced it. |
| Separate test and real data | Done for development (synthetic data only); keep a separate instance for testing. |
| Retention and deletion rules | Hospital policy decides; the app needs a delete function. |
| Security review by hospital IT | Not started. |

## Testing before hosting

Two options need no hosting decision:

1. **Evaluation container:** `sponsor_eval.py` runs in a container on the
   hospital's own labelled reports and produces aggregate numbers only (counts
   under 11 suppressed). This answers "does it work on real data?" without
   moving any PHI. See [EVALUATION_CONTAINER.md](EVALUATION_CONTAINER.md).
2. **Demo on synthetic data only:** the app with the synthetic reports runs on
   any laptop for a walkthrough. It must never hold real reports.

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
  hospital's real volumes and reading times are needed to put a number on it.
- **Risk:** about 4% of harmed patients are not flagged at the default cutoff
  (see README.md, "Known limitations"); the app is a way to order the queue, not a
  reason to skip reports.

## Decisions for the hospital

1. On-premises server or the hospital's cloud account.
2. Which single sign-on system, and who may see which units' reports.
3. A scheduled MIDAS export or a manual daily upload.
4. Who owns, patches and backs up the server.
