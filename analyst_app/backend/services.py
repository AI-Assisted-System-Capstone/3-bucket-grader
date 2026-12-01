import threading
from collections import Counter
from datetime import date
from typing import Protocol

from .batches import review_order, review_tier
from .dashboard import data_as_of
from .explain import safety_flags
from .contracts import AIResult, EventInput, now
from .inference import (
    EventTypeService,
    FixtureEventType,
    FixtureSeverity,
    DistilBertSeverityService,
    SeverityService,
    UnavailableModel,
)
from .patterns import PatternService, weekly_trend


# Authored text only; never stored. Used to prove a loaded model can predict.
SELF_CHECK_EVENT = EventInput(
    event_id="startup-self-check",
    event_comments="Synthetic startup self-check narrative, not a real report.",
    event_date=date(2000, 1, 1),
)


def load_severity(settings):
    """DistilBERT when chosen (or, on "auto", when its files exist); else the
    word-counting model."""
    from pathlib import Path

    use_bert = settings.severity_model == "distilbert" or (
        settings.severity_model == "auto"
        and (Path(settings.distilbert_artifacts) / "config.json").is_file()
    )
    if use_bert:
        return DistilBertSeverityService.load_model(
            settings.severity_repo, settings.severity_artifacts, settings.distilbert_artifacts
        )
    return SeverityService.load_model(settings.severity_repo, settings.severity_artifacts)


class JobQueue(Protocol):
    def enqueue(self, tasks, function, *args) -> None: ...


class BackgroundQueue:
    def enqueue(self, tasks, function, *args):
        tasks.add_task(self.run, function, *args)

    @staticmethod
    def run(function, *args):
        # Background exceptions must never bubble into event submission or log PHI.
        # Services persist expected per-model failures themselves. For unexpected
        # worker failures, retain the stored event and expose a sanitized failed job.
        try:
            function(*args)
        except Exception:
            owner = getattr(function, "__self__", None)
            if owner is not None and args:
                try:
                    key = args[0]
                    owner.db.put(
                        "ai_results",
                        key,
                        AIResult(
                            event_id=key,
                            status="failed",
                            errors={
                                "worker": "Background processing failed; queue analysis to retry"
                            },
                        ).model_dump(mode="json"),
                    )
                    owner.db.audit("ai.worker_failed", key)
                except Exception:
                    pass  # storage failure cannot be recovered in an in-process queue


class Services:
    def __init__(self, settings, db, encoder=None):
        self.settings, self.db = settings, db
        self.lock = threading.RLock()
        self.batch_lock = threading.Lock()
        self.active_batches = set()
        self.db.recover_batches()
        self.queue = BackgroundQueue()
        self.startup_errors = {}
        if settings.fixture_mode:
            self.severity, self.event_type = FixtureSeverity(), FixtureEventType()
        else:
            self.severity = self._load(
                "severity",
                lambda: load_severity(settings),
                self_check=True,
            )
            self.event_type = self._load(
                "event_type",
                lambda: EventTypeService.load_model(
                    settings.event_type_repo, settings.event_type_artifacts
                ),
                self_check=True,
            )
        self.pattern = self._load("pattern", lambda: PatternService(settings, db, encoder))
        self.rebuild_status = {"status": "idle"}

    def _load(self, name, function, self_check=False):
        try:
            model = function()
            if self_check:
                # Artifacts can unpickle under an incompatible library version and
                # only fail at prediction time; surface that in startup status.
                model.predict_event(SELF_CHECK_EVENT)
            return model
        except Exception as exc:
            # No exception messages/stack traces: third-party errors can echo input.
            self.startup_errors[name] = (
                type(exc).__name__ + ": check local model configuration/artifacts"
            )
            return UnavailableModel()

    def pending(self, key):
        result = AIResult(
            event_id=key,
            model_versions={
                name: getattr(self, name).version for name in ("severity", "event_type", "pattern")
            },
        ).model_dump(mode="json")
        self.db.put("ai_results", key, result)

    def analyze(self, key, refresh_summaries=True):
        with self.lock:
            record = self.db.get("events", key)
            if not record:
                return
            event = EventInput(**{k: record[k] for k in EventInput.model_fields if k in record})
            result = AIResult(event_id=key)
            for name in ("severity", "event_type"):
                model = getattr(self, name)
                result.model_versions[name] = model.version
                try:
                    setattr(result, name, model.predict_event(event))
                except Exception as exc:
                    result.errors[name] = type(exc).__name__ + ": analysis unavailable"
            result.model_versions["pattern"] = self.pattern.version
            try:
                result.similar_events, result.themes, result.novelty = self.pattern.analyze(
                    record
                )
            except Exception as exc:
                result.errors["pattern"] = type(exc).__name__ + ": analysis unavailable"
            result.status = (
                "complete"
                if not result.errors
                else ("failed" if len(result.errors) == 3 else "partial")
            )
            payload = result.model_dump(mode="json")
            self.db.put("ai_results", key, payload)
            if refresh_summaries:
                self.refresh_summaries()
            self.db.audit("ai." + result.status, key)
            return payload

    def queue_batch(self, tasks, key):
        with self.batch_lock:
            batch = self.db.get("import_batches", key)
            if key in self.active_batches or batch["status"] == "complete":
                return False
            if batch["status"] != "pending":
                self.db.put("import_batches", key, dict(batch, status="pending"))
            self.active_batches.add(key)
            tasks.add_task(self.analyze_batch, key)
        return True

    def batch_summary(self, batch):
        return dict(batch, status="processing" if batch["status"] == "pending" else batch["status"])

    def analyze_batch(self, key):
        results = {}
        try:
            batch = self.db.get("import_batches", key)
            events = [self.db.get("events", event_id) for event_id in batch["event_ids"]]
            for event in sorted(events, key=lambda record: record["event_date"]):
                # A report already graded by the same models (a re-uploaded
                # export) keeps its result instead of being graded again.
                stored = self.db.get("ai_results", event["id"])
                current = {
                    "severity": getattr(self.severity, "version", None),
                    "event_type": getattr(self.event_type, "version", None),
                    "pattern": getattr(self.pattern, "version", None),
                }
                if stored and stored.get("status") == "complete" and stored.get("model_versions") == current:
                    result = stored
                else:
                    result = self.analyze(event["id"], refresh_summaries=False)
                results[event["id"]] = {
                    field: result[field]
                    for field in (
                        "event_id",
                        "severity",
                        "event_type",
                        "novelty",
                        "status",
                        "model_versions",
                        "errors",
                        "created_at",
                    )
                }
                results[event["id"]]["safety_flags"] = safety_flags(event["event_comments"])
                results[event["id"]]["batch_tier"] = review_tier(result, event["event_comments"])
            with self.lock:
                self.refresh_summaries()
            batch.update(
                status="complete",
                results=results,
                fixture_mode=self.settings.fixture_mode,
                event_ids=sorted(
                    batch["event_ids"], key=lambda key: review_order({"ai": results[key]})
                ),
                counts=dict(Counter(result["batch_tier"] for result in results.values())),
            )
            self.db.put("import_batches", key, batch)
            self.maybe_regroup()
        except Exception:
            # Keep what finished so analysts still see it, and give the rest a
            # visible failed result instead of leaving them pending forever.
            try:
                batch = self.db.get("import_batches", key)
                if batch:
                    for event_id in batch["event_ids"]:
                        stored = self.db.get("ai_results", event_id)
                        if event_id in results or (stored and stored["status"] != "pending"):
                            continue
                        self.db.put(
                            "ai_results",
                            event_id,
                            AIResult(
                                event_id=event_id,
                                status="failed",
                                errors={
                                    "worker": "Batch processing failed; retry the batch"
                                },
                            ).model_dump(mode="json"),
                        )
                        self.db.audit("ai.worker_failed", event_id)
                    self.db.put(
                        "import_batches",
                        key,
                        dict(
                            batch,
                            status="failed",
                            results=results,
                            counts=dict(
                                Counter(result["batch_tier"] for result in results.values())
                            ),
                        ),
                    )
            except Exception:
                pass  # storage failure cannot be recovered in an in-process queue
        finally:
            with self.batch_lock:
                self.active_batches.discard(key)

    def refresh_summaries(self):
        """Incremental membership changes update counts without reclustering."""
        from datetime import date

        events = {r["id"]: r for r in self.db.all("events")}
        ai = {r["event_id"]: r for r in self.db.all("ai_results")}
        membership = self.db.all("event_themes")
        as_of = data_as_of(events.values())
        for theme in self.db.all("themes"):
            members = [
                events[m["event_id"]] for m in membership if m["theme_id"] == theme["theme_id"]
            ]
            dates = [date.fromisoformat(r["event_date"]) for r in members]
            theme.update(
                event_count=len(members),
                first_seen=min(dates).isoformat() if dates else None,
                last_seen=max(dates).isoformat() if dates else None,
                location_distribution=dict(
                    Counter(r["location_name"] or "Unspecified" for r in members)
                ),
                facility_distribution=dict(
                    Counter(r["facility"] or "Unspecified" for r in members)
                ),
                event_type_distribution=dict(
                    Counter(
                        (ai.get(r["id"], {}).get("event_type") or {}).get(
                            "event_type_code", "unavailable"
                        )
                        for r in members
                    )
                ),
                severity_distribution=dict(
                    Counter(
                        (ai.get(r["id"], {}).get("severity") or {}).get("grade", "unavailable")
                        for r in members
                    )
                ),
            )
            self.db.put("themes", theme["theme_id"], theme)
            self.db.put(
                "trend_results",
                theme["theme_id"],
                weekly_trend(theme["theme_id"], dates, self.settings, as_of),
            )

    def result(self, key):
        result = self.db.get("ai_results", key)
        if not result:
            return AIResult(event_id=key)
        # Memberships are current even if the classifier result predates a rebuild.
        themes = [m for m in self.db.all("event_themes") if m["event_id"] == key]
        for m in themes:  # show the theme's current name, including analyst renames
            theme = self.db.get("themes", m["theme_id"])
            if theme:
                m["label"] = theme["name"]
        result["themes"] = themes
        record = self.db.get("events", key) or {}
        result["safety_flags"] = safety_flags(record.get("event_comments"))
        result["trend_context"] = [self.db.get("trend_results", m["theme_id"]) for m in themes]
        return AIResult(**result)

    def rebuild(self):
        self.rebuild_status = {"status": "running", "created_at": now()}
        try:
            themes = self.pattern.rebuild(lock=self.lock)
            with self.lock:
                self.refresh_summaries()
            self.rebuild_status = {
                "status": "complete",
                "theme_count": len(themes),
                "created_at": now(),
            }
        except Exception as exc:
            self.rebuild_status = {
                "status": "failed",
                "error": type(exc).__name__ + ": pattern rebuild unavailable",
                "created_at": now(),
            }

    def maybe_regroup(self):
        """Regroup themes in the background once about a day's worth of new
        reports has arrived; smaller uploads only join existing themes."""
        if self.settings.auto_regroup_after <= 0:
            return False
        if self.rebuild_status.get("status") in ("queued", "running"):
            return False
        last = (self.db.get("pattern_state", "regrouped") or {}).get("report_count")
        if last is None:  # workspaces grouped before this was recorded
            last = len({m["event_id"] for m in self.db.all("event_themes")})
        if len(self.db.all("events")) - last < self.settings.auto_regroup_after:
            return False
        self.rebuild_status = {"status": "queued", "created_at": now()}
        threading.Thread(target=self.rebuild, daemon=True).start()
        return True
