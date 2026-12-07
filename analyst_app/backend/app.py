import base64
import hmac
import os
import re
from collections import Counter
import sqlite3
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import List, Literal, Optional
from uuid import UUID

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool

from . import auth
from .batches import ImportErrorDetail, MAX_UPLOAD_BYTES, read_workbook, review_order, review_tier
from .config import Settings
from .explain import KEYWORD_BOOST, MIN_SEARCH_SIMILARITY, contributing_factors, enrich_matches, key_terms, medications, searchable
from .insights import cell_reports, medication_reports, medication_table, theme_trends
from .theme_labels import describe
from .patterns import theme_signature
from .contracts import (
    AIResult,
    BatchSummary,
    BatchWorklist,
    DashboardResult,
    AnalyzeRequest,
    EventInput,
    EventList,
    EventRecord,
    FeedbackInput,
    FilterOptions,
    SearchRequest,
    SimilarResult,
    ThemeRename,
    ThemeResult,
    TrendResult,
)
from .services import Services
from .storage import Database, ImportConflict
from .dashboard import event_rows, matches_filter, overview


def create_app(settings=None, encoder=None, oidc_transport=None):
    settings = settings or Settings.from_env()
    # No network model lookup, telemetry or cloud inference, even during startup.
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )

    @asynccontextmanager
    async def lifespan(app):
        app.state.db = Database(settings.database)
        app.state.services = Services(settings, app.state.db, encoder)

        def warm():
            # Decode the large tables once at startup so the first page view is fast.
            for tables in (
                ("events", "ai_results", "analyst_feedback"),
                ("events", "ai_results", "analyst_feedback", "themes", "trend_results"),
                ("events", "ai_results", "themes", "event_themes"),
                ("events", "ai_results"),
            ):
                try:
                    app.state.db.snapshot(*tables)
                except Exception:
                    return  # only an optimisation (e.g. database gone at shutdown)

        if settings.warm_cache:
            threading.Thread(target=warm, daemon=True).start()
        yield

    app = FastAPI(title="MIDAS local analyst MVP", lifespan=lifespan, docs_url=None, redoc_url=None)
    hosts = ["localhost", "127.0.0.1", "testserver"]
    origins = {
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    }
    for host in filter(None, (h.strip() for h in settings.public_host.split(","))):
        hosts.append(host)
        origins.add("https://" + host)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    def signed_in(request):
        if not settings.access_password:
            return True
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("basic "):
            return False
        try:
            _, _, password = base64.b64decode(header[6:]).decode("utf-8").partition(":")
        except (ValueError, UnicodeDecodeError):
            return False
        return hmac.compare_digest(password, settings.access_password)

    @app.middleware("http")
    async def local_boundary(request: Request, call_next):
        if not signed_in(request):
            return JSONResponse(
                {"detail": "Sign in to view this demo"},
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="MIDAS demo", charset="UTF-8"'},
            )
        blocked = auth.gate(request, settings)
        if blocked is not None:
            return blocked
        origin = request.headers.get("origin")
        same_origin = origin and origin.split("://", 1)[-1] == request.headers.get("host")
        if origin and origin not in origins and not same_origin:
            return JSONResponse({"detail": "Cross-origin access disabled"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'"
        )
        return response

    # Sign-in with Microsoft, when configured. Added after the middleware above
    # so its session is available there, and before the routes below so
    # /auth/* is not taken by the page catch-all.
    auth.setup(app, settings, transport=oidc_transport)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # FastAPI's default response echoes invalid input values, possibly PHI.
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    dict(loc=e["loc"], type=e["type"], msg="Invalid or missing field")
                    for e in exc.errors()
                ]
            },
        )

    def event(key):
        try:
            UUID(key)
        except ValueError:
            raise HTTPException(404, "Event not found")
        value = app.state.db.get("events", key)
        if value is None:
            raise HTTPException(404, "Event not found")
        return value

    def theme(key):
        value = app.state.db.get("themes", key)
        if value is None:
            raise HTTPException(404, "Pattern not found")
        text_of = lambda i: (app.state.db.get("events", i) or {}).get("event_comments", "")
        return dict(
            {k: v for k, v in value.items() if k != "centroid"}, **describe(value, text_of)
        )

    def batch(key):
        value = app.state.db.get("import_batches", key)
        if value is None:
            raise HTTPException(404, "Upload batch not found")
        return value

    @app.get("/api/health")
    def health():
        s = app.state.services
        return dict(
            status="local-development",
            fixture_mode=settings.fixture_mode,
            models={
                name: getattr(s, name).version for name in ("severity", "event_type", "pattern")
            },
            errors=s.startup_errors,
            rebuild=s.rebuild_status,
            regrouped_at=(app.state.db.get("pattern_state", "regrouped") or {}).get("created_at"),
            demo_notice=settings.demo_notice,
        )

    @app.post("/api/events", status_code=201, response_model=EventRecord)
    def create_event(data: EventInput, background: BackgroundTasks):
        try:
            record = app.state.db.create_event(data)
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Source event ID already exists")
        app.state.services.pending(record["id"])
        app.state.services.queue.enqueue(background, app.state.services.analyze, record["id"])
        return dict(**record, analysis_status="pending")

    @app.get("/api/events", response_model=EventList)
    def events(
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
        filter: Literal[
            "all", "unreviewed", "priority", "reviewed", "analysis_issues", "novel"
        ] = "all",
        tier: Literal["", "immediate", "secondary", "routine", "unscored"] = "",
        location: str = Query("", max_length=200),
        service: str = Query("", max_length=200),
        date_from: Optional[date] = None,
        date_to: Optional[date] = None,
    ):
        records = []
        for r in event_rows(app.state.db.snapshot("events", "ai_results", "analyst_feedback")):
            if not matches_filter(r, filter):
                continue
            if location and (r.get("location_name") or "") != location:
                continue
            if service and (r.get("encounter_service") or "") != service:
                continue
            day = str(r.get("event_date") or "")
            if date_from and day < date_from.isoformat():
                continue
            if date_to and day > date_to.isoformat():
                continue
            r["batch_tier"] = review_tier(r["ai"], r["event_comments"]) if r["ai"] else None
            if tier and (r["batch_tier"] or "unscored") != tier:
                continue
            records.append(r)
        records.sort(key=review_order)
        return dict(
            total=len(records),
            items=records[offset : offset + limit],
        )

    @app.post("/api/batches", status_code=202, response_model=BatchSummary)
    async def upload_batch(request: Request, background: BackgroundTasks):
        if (
            request.headers.get("content-type")
            != "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ):
            raise HTTPException(415, "Choose a MIDAS Excel .xlsx export.")
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Choose an Excel workbook no larger than 8 MB.")
            content.extend(chunk)
        try:
            reports = await run_in_threadpool(read_workbook, content)
            saved = await run_in_threadpool(
                app.state.db.create_batch, reports, settings.fixture_mode
            )
        except ImportErrorDetail as error:
            raise HTTPException(422, str(error)) from None
        except ImportConflict as error:
            raise HTTPException(409, str(error)) from None
        app.state.services.queue_batch(background, saved["id"])
        return app.state.services.batch_summary(saved)

    @app.get("/api/batches", response_model=List[BatchSummary])
    def batches():
        return [app.state.services.batch_summary(item) for item in app.state.db.batch_history()]

    @app.get("/api/batches/{key}", response_model=BatchWorklist)
    def batch_worklist(
        key: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500)
    ):
        saved = batch(key)
        snapshot = app.state.db.snapshot("events", "analyst_feedback", "ai_results")
        members = set(saved["event_ids"])
        snapshot["events"] = [record for record in snapshot["events"] if record["id"] in members]
        if saved["status"] not in ("pending", "processing"):
            # A finished upload shows its results as they were when it ran.
            snapshot["ai_results"] = list(saved["results"].values())
        # While it runs, current results, so reports graded earlier keep showing.
        rows = {record["id"]: record for record in event_rows(snapshot)}
        records = [rows[event_id] for event_id in saved["event_ids"]]
        done = saved["status"] not in ("pending", "processing")
        for record in records:
            # Recomputed so batches saved before a rule change rank like the worklist.
            ready = record["ai"] and record["ai"].get("status") in ("complete", "partial")
            record["batch_tier"] = (
                review_tier(record["ai"], record["event_comments"]) if ready else None
            )
        if done:
            records.sort(key=review_order)
        summary = app.state.services.batch_summary(saved)
        if not done:
            stored = {r["event_id"]: r for r in app.state.db.snapshot("ai_results")["ai_results"]}
            summary["analyzed_count"] = sum(
                1
                for event_id in saved["event_ids"]
                if (stored.get(event_id) or {}).get("status", "pending") != "pending"
            )
        if done:
            summary["counts"] = dict(Counter(r["batch_tier"] for r in records if r["batch_tier"]))
        return dict(
            batch=summary,
            total=len(records),
            items=records[offset : offset + limit],
        )

    @app.post("/api/batches/{key}/retry", status_code=202, response_model=BatchSummary)
    def retry_batch(key: str, background: BackgroundTasks):
        batch(key)
        if not app.state.services.queue_batch(background, key):
            raise HTTPException(409, "This batch is already running or complete.")
        return app.state.services.batch_summary(batch(key))

    @app.get("/api/events/{key}", response_model=EventRecord)
    def get_event(key: str):
        decisions = [r for r in app.state.db.all("analyst_feedback") if r["event_id"] == key]
        record = event(key)
        if auth.current_user.get():
            app.state.db.audit("event.viewed", key)  # who opened which report
        return dict(
            **record,
            facts=dict(
                medications=medications(record),
                contributing_factors=contributing_factors(record.get("event_comments")),
            ),
            analyst_decisions=decisions,
            review_status="reviewed" if decisions else "unreviewed",
        )

    @app.post("/api/ai/analyze", status_code=202)
    def analyze(data: AnalyzeRequest, background: BackgroundTasks):
        for key in data.event_ids:
            event(key)
        for key in set(data.event_ids):
            app.state.services.pending(key)
            app.state.services.queue.enqueue(background, app.state.services.analyze, key)
        return {"status": "queued", "event_ids": data.event_ids}

    @app.get("/api/events/{key}/ai", response_model=AIResult)
    def get_ai(key: str):
        event(key)
        with app.state.services.lock:
            return app.state.services.result(key)

    @app.get("/api/events/{key}/similar", response_model=List[SimilarResult])
    def similar(key: str, top_n: int = Query(5, ge=1, le=10000)):
        record = event(key)
        with app.state.services.lock:
            pattern = app.state.services.pattern
            if not hasattr(pattern, "analyze"):
                raise HTTPException(503, "Local embedding model unavailable")
            stored = app.state.db.get("event_embeddings", key)
            if not stored or stored["model_version"] != pattern.version:
                raise HTTPException(409, "Report embedding pending; queue analysis first")
            vector = stored["vector"]
            pattern.refresh()
            matches = pattern.store.search(
                vector,
                top_n,
                before=record["event_date"],
                exclude=key,
                after=pattern.lookback_start(record["event_date"]),
            )
            ai = app.state.db.get("ai_results", key) or {}
            own_type = (ai.get("event_type") or {}).get("event_type_label", "")
            return enrich_matches(matches, record, app.state.db, own_type)

    @app.post("/api/search", response_model=List[SimilarResult])
    def search(data: SearchRequest):
        with app.state.services.lock:
            pattern = app.state.services.pattern
            if not hasattr(pattern, "search"):
                raise HTTPException(503, "Local embedding model unavailable")
            location = data.location_name.strip().lower()
            service = data.encounter_service.strip().lower()
            start = data.date_from.isoformat() if data.date_from else None
            end = data.date_to.isoformat() if data.date_to else None

            def where(r):
                return (
                    (not location or str(r.get("location_name") or "").lower() == location)
                    and (not service or str(r.get("encounter_service") or "").lower() == service)
                    and (start is None or r["event_date"] >= start)
                    and (end is None or r["event_date"] <= end)
                )

            filtered = location or service or start or end
            # Hybrid ranking: meaning first, plus a boost for reports containing the
            # exact words typed (drug names, device names) that meaning alone can miss.
            pool = pattern.search(
                data.query, len(pattern.store.records) or 1, where=where if filtered else None
            )
            terms = key_terms(data.query)
            if terms:
                texts = {r["id"]: searchable(r) for r in pattern.store.records}
                for match in pool:
                    text = texts.get(match["event_id"], "")
                    hits = sum(1 for t in terms if re.search(r"\b" + re.escape(t), text))
                    match["_rank"] = match["similarity"] + KEYWORD_BOOST * hits / len(terms)
                    match["_hits"] = hits
                pool.sort(key=lambda m: (-m.get("_rank", m["similarity"]), m["event_id"]))
            # Gibberish still scores ~0.3 against every report; below this a match
            # only counts if it contains a word that was typed.
            pool = [
                m for m in pool if m["similarity"] >= MIN_SEARCH_SIMILARITY or m.get("_hits")
            ]
            matches = [
                {k: v for k, v in m.items() if not k.startswith("_")} for m in pool[: data.top_n]
            ]
            return enrich_matches(matches, {"event_comments": data.query}, app.state.db)

    @app.get("/api/filters", response_model=FilterOptions)
    def filter_options():
        records = app.state.db.all("events")

        def distinct(field):
            values = {str(r.get(field) or "").strip() for r in records}
            return sorted(v for v in values if v and v.lower() not in {"none", "nan"})

        dates = sorted(r["event_date"] for r in records if r.get("event_date"))
        return dict(
            locations=distinct("location_name"),
            services=distinct("encounter_service"),
            date_min=dates[0] if dates else None,
            date_max=dates[-1] if dates else None,
        )

    @app.post("/api/events/{key}/feedback", status_code=201)
    def feedback(key: str, data: FeedbackInput):
        event(key)
        return app.state.db.feedback(key, data)

    # The signed-in person's own slice of the audit log, in words.
    ACTIVITY = {
        "user.signed_in": "Signed in",
        "user.signed_out": "Signed out",
        "event.viewed": "Opened a report",
        "analyst.decision_recorded": "Saved a decision",
        "batch.uploaded": "Uploaded a MIDAS export",
        "pattern.renamed": "Renamed a theme",
    }

    def my_reviews(user):
        """The signed-in person's decisions, newest first, each with the title
        the app shows for it (event date · location)."""
        reviewer = user["email"] if user else "local-analyst"
        reviews = sorted(
            (r for r in app.state.db.all("analyst_feedback") if r.get("actor") == reviewer),
            key=lambda r: r["created_at"], reverse=True,
        )
        rows = []
        for r in reviews:
            e = app.state.db.get("events", r["event_id"]) or {}
            title = " · ".join(str(v) for v in (e.get("event_date"), e.get("location_name")) if v) or "Report"
            rows.append(dict(event_id=r["event_id"], title=title, grade=r["grade"],
                             event_type_code=r["event_type_code"], created_at=r["created_at"]))
        return rows

    @app.get("/api/me")
    def me():
        user = auth.current_user.get()
        actor = user["email"] if user else "local-session"
        reviews = my_reviews(user)
        entries = sorted(
            (a for a in app.state.db.all("audit_log") if a.get("actor") == actor and a["action"] in ACTIVITY),
            key=lambda a: a["created_at"], reverse=True,
        )
        return dict(
            auth_enabled=auth.enabled(settings),
            user=None if user is None else {k: user[k] for k in ("name", "email", "signed_in_at")},
            review_count=len(reviews),
            reviews=reviews[:10],  # the rest are on /profile/reviews
            activity=[
                dict(
                    action=ACTIVITY[a["action"]],
                    created_at=a["created_at"],
                    event_id=a["subject_id"] if a["action"] in ("event.viewed", "analyst.decision_recorded") else None,
                )
                for a in entries[:30]
            ],
        )

    @app.get("/api/me/reviews")
    def all_my_reviews(q: str = Query("", max_length=200)):
        """All of the signed-in person's reviews; `q` keeps those whose title
        contains that exact text (capitals ignored)."""
        reviews = my_reviews(auth.current_user.get())
        words = q.strip().lower()
        matches = [r for r in reviews if words in r["title"].lower()] if words else reviews
        return dict(total=len(reviews), matches=matches)

    def live_counts():
        # Analysis after a rebuild can add or drop memberships; count them now so
        # the theme card and the theme's report list always agree.
        return Counter(m["theme_id"] for m in app.state.db.all("event_themes"))

    @app.get("/api/patterns", response_model=List[ThemeResult])
    def patterns():
        counts = live_counts()
        return [
            dict(
                theme(t["theme_id"]),
                event_count=counts[t["theme_id"]],
                trend=app.state.db.get("trend_results", t["theme_id"]),
            )
            for t in app.state.db.all("themes")
        ]

    @app.post("/api/patterns/rebuild", status_code=202)
    def rebuild(background: BackgroundTasks):
        s = app.state.services
        if s.rebuild_status["status"] in ("queued", "running"):
            raise HTTPException(409, "Rebuild already queued")
        s.rebuild_status = {"status": "queued"}
        s.queue.enqueue(background, s.rebuild)
        return {"status": "queued"}

    @app.get("/api/patterns/{key}", response_model=ThemeResult)
    def get_pattern(key: str):
        return dict(
            theme(key), event_count=live_counts()[key], trend=app.state.db.get("trend_results", key)
        )

    @app.post("/api/patterns/{key}/name", response_model=ThemeResult)
    def rename_pattern(key: str, data: ThemeRename):
        with app.state.services.lock:
            stored = app.state.db.get("themes", key)
            if stored is None:
                raise HTTPException(404, "Pattern not found")
            name = " ".join(data.name.split())
            stored.update(name=name, renamed=True)
            app.state.db.put("themes", key, stored)
            # Kept by keywords so the name survives the next rebuild.
            saved = app.state.db.get("pattern_state", "theme_names") or {"names": {}}
            saved["names"][theme_signature(stored["keywords"])] = name
            app.state.db.put("pattern_state", "theme_names", saved)
            app.state.db.audit("pattern.renamed", key)
        return dict(**theme(key), trend=app.state.db.get("trend_results", key))

    @app.get("/api/patterns/{key}/events", response_model=EventList)
    def pattern_events(
        key: str, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)
    ):
        theme(key)
        ids = {m["event_id"] for m in app.state.db.all("event_themes") if m["theme_id"] == key}
        records = [
            r
            for r in event_rows(app.state.db.snapshot("events", "ai_results", "analyst_feedback"))
            if r["id"] in ids
        ]
        return {
            "total": len(records),
            "items": records[offset : offset + limit],
        }

    @app.get("/api/trends", response_model=List[TrendResult])
    def trends():
        return app.state.db.all("trend_results")

    @app.get("/api/trends/{key}", response_model=TrendResult)
    def trend(key: str):
        value = app.state.db.get("trend_results", key)
        if value is None:
            raise HTTPException(404, "Trend not found")
        return value

    @app.get("/api/theme-trends")
    def theme_trend_table(
        period: Literal["week", "month"] = "week",
        location: str = Query("", max_length=200),
        service: str = Query("", max_length=200),
        severity: Literal["", "none", "some", "serious", "harm"] = "",
        theme_id: str = Query("", max_length=100),
    ):
        if theme_id:
            theme(theme_id)
        return theme_trends(
            app.state.db.snapshot("events", "ai_results", "themes", "event_themes"),
            settings,
            period,
            location,
            service,
            severity,
            theme_id,
        )

    @app.get("/api/theme-trends/reports")
    def theme_trend_reports(
        start: date,
        period: Literal["week", "month"] = "week",
        location: str = Query("", max_length=200),
        service: str = Query("", max_length=200),
        severity: Literal["", "none", "some", "serious", "harm"] = "",
        theme_id: str = Query("", max_length=100),
        area: str = Query("", max_length=100),
        row: Literal["", "all", "unthemed"] = "",
    ):
        return cell_reports(
            app.state.db.snapshot("events", "ai_results", "themes", "event_themes"),
            period, start.isoformat(), location, service, severity, theme_id, area, row,
        )

    @app.get("/api/medications")
    def medications_by_department(
        group: Literal["location", "service"] = "location",
        severity: Literal["", "none", "some", "serious", "harm"] = "",
    ):
        return medication_table(app.state.db.snapshot("events", "ai_results"), group, severity)

    @app.get("/api/medications/reports")
    def medication_report_list(
        medication: str = Query(..., min_length=1, max_length=200),
        group: Literal["location", "service"] = "location",
        severity: Literal["", "none", "some", "serious", "harm"] = "",
        department: str = Query("", max_length=200),
    ):
        return medication_reports(
            app.state.db.snapshot("events", "ai_results"), group, severity, department, medication
        )

    def tutorial_files():
        folder = Path(settings.tutorial_dir) if settings.tutorial_dir else None
        if not folder or not folder.is_dir():
            return {}
        # A short "Quick demo" file, if present, is listed first.
        files = sorted(folder.glob("*.xlsx"), key=lambda f: (not f.name.startswith("Quick"), f.name))
        return {f.name: f for f in files}

    @app.get("/api/tutorial-exports")
    def tutorial_exports():
        return [dict(name=name, size=path.stat().st_size) for name, path in tutorial_files().items()]

    @app.get("/api/tutorial-exports/{name}")
    def tutorial_export(name: str):
        path = tutorial_files().get(name)
        if path is None:
            raise HTTPException(404, "Sample export not found")
        return FileResponse(
            path,
            filename=name,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    @app.get("/api/dashboard", response_model=DashboardResult)
    def dashboard():
        return dict(
            fixture_mode=settings.fixture_mode,
            **overview(
                app.state.db.snapshot(
                    "events", "ai_results", "analyst_feedback", "themes", "trend_results"
                )
            ),
        )

    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def client(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            return FileResponse(dist / "index.html")

    return app
