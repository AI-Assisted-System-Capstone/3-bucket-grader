"""Read-only dashboard projections. Analyst review never alters AI predictions."""

from datetime import date, timedelta

from .batches import review_order, review_tier
from .contracts import now
from .explain import safety_flags
from .theme_labels import describe


def event_rows(snapshot):
    ai = {r["event_id"]: r for r in snapshot["ai_results"]}
    decisions = {}
    for d in snapshot["analyst_feedback"]:
        decisions.setdefault(d["event_id"], []).append(d)
    reviewed = set(decisions)
    return sorted(
        [
            dict(
                **r,
                ai=dict(ai[r["id"]], safety_flags=safety_flags(r.get("event_comments")))
                if r["id"] in ai
                else None,
                review_status="reviewed" if r["id"] in reviewed else "unreviewed",
                analyst_decisions=decisions.get(r["id"], []),
            )
            for r in snapshot["events"]
        ],
        key=lambda r: (r["event_date"], r["created_at"], r["id"]),
        reverse=True,
    )


def is_priority(record):
    """Review first: flagged by the model or by the death/cardiac-arrest rule."""
    return review_tier(record.get("ai"), record.get("event_comments")) == "immediate"


def matches_filter(record, selected):
    if selected == "unreviewed":
        return record["review_status"] == "unreviewed"
    if selected == "priority":
        return record["review_status"] == "unreviewed" and is_priority(record)
    if selected == "reviewed":
        return record["review_status"] == "reviewed"
    if selected == "novel":
        return bool(((record.get("ai") or {}).get("novelty") or {}).get("novel"))
    if selected == "analysis_issues":
        return (record.get("ai") or {}).get("status") in ("partial", "failed")
    return True


def data_as_of(records):
    """Newest report date: trends are judged against the data, not today's date,
    so an imported historical export is not "out of date" by default."""
    dates = [r["event_date"] for r in records if r.get("event_date")]
    return date.fromisoformat(max(dates)) if dates else date.today()


def overview(snapshot, today=None):
    today = today or data_as_of(snapshot["events"])
    rows = event_rows(snapshot)
    waiting = [r for r in rows if matches_filter(r, "unreviewed")]
    # The same ranking as the worklist, so both pages agree on what comes first.
    queue = sorted(waiting, key=review_order)[:6]
    for r in queue + rows[:6]:
        r["batch_tier"] = review_tier(r.get("ai"), r.get("event_comments")) if r.get("ai") else None
    trends = {r["theme_id"]: r for r in snapshot["trend_results"]}
    # Same "last complete week" weekly_trend reports for this as-of date.
    last_complete_end = today - timedelta(days=today.weekday() + 1)
    patterns = []
    texts = {r["id"]: r.get("event_comments", "") for r in snapshot["events"]}
    for theme in snapshot["themes"]:
        trend = trends.get(theme["theme_id"])
        patterns.append(
            dict(
                **{k: v for k, v in theme.items() if k != "centroid"},
                **describe(theme, texts.get),
                trend=trend,
                trend_stale=bool(trend and trend["period_end"] != last_complete_end.isoformat()),
            )
        )
    return dict(
        generated_at=now(),
        event_count=len(rows),
        reviewed_count=len(rows) - len(waiting),
        unreviewed_count=len(waiting),
        high_priority_count=sum(is_priority(r) for r in rows),
        priority_unreviewed_count=sum(is_priority(r) for r in waiting),
        analysis_issue_count=sum(matches_filter(r, "analysis_issues") for r in rows),
        pending_analysis_count=sum(
            (r.get("ai") or {}).get("status", "pending") == "pending" for r in rows
        ),
        novel_count=sum(matches_filter(r, "novel") for r in rows),
        safety_flag_count=sum(bool((r.get("ai") or {}).get("safety_flags")) for r in waiting),
        emerging_pattern_count=sum(
            p["trend"] is not None and p["trend"]["status"] == "emerging" and not p["trend_stale"]
            for p in patterns
        ),
        review_queue=queue,
        recent_events=rows[:6],
        patterns=patterns,
    )
