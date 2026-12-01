"""Theme counts over time and medication counts by department.

Both read only stored reports, their AI results and theme memberships, and
return counts: no report text leaves this module.
"""

from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from .explain import medications
from .theme_labels import AREAS, OTHER, describe

SEVERITY_FILTERS = ("", "none", "some", "serious", "harm")
GROUP_FIELDS = {"location": "location_name", "service": "encounter_service"}


GRADE_GROUP = {"A": "none", "B1": "none", "B2": "none", "C": "none", "D": "none",
               "E": "some", "F": "some", "G": "serious", "H": "serious", "I": "serious"}


def _bucket(ai):
    """Harm group of the AI's suggested grade, the one every page shows
    (the separate bucket head can disagree with the letter grade)."""
    return GRADE_GROUP.get(((ai or {}).get("severity") or {}).get("grade"))


def keep(record, ai, location="", service="", severity=""):
    if location and str(record.get("location_name") or "").lower() != location.lower():
        return False
    if service and str(record.get("encounter_service") or "").lower() != service.lower():
        return False
    bucket = _bucket(ai)
    if severity == "harm":
        return bucket in ("some", "serious")
    if severity:
        return bucket == severity
    return True


def period_start(day, period):
    return day.replace(day=1) if period == "month" else day - timedelta(days=day.weekday())


def _periods(first, last, period):
    out, current = [], period_start(first, period)
    while current <= last:
        out.append(current)
        if period == "month":
            current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
        else:
            current += timedelta(weeks=1)
    return out


SPIKE_MINIMUM = 5  # fewer reports than this in a period is never called a spike


def spikes(counts, minimum, z_threshold, window=4):
    """Indexes of periods well above the few periods before them.

    A spike needs at least max(`minimum`, 5) reports, at least double the
    average of the previous `window` periods, and a z-score of at least
    `z_threshold` against them (with a Poisson floor so small or flat
    baselines do not explode). Going from 1 to 3 reports is not a spike.
    """
    found = []
    for i, count in enumerate(counts):
        before = counts[max(0, i - window) : i]
        if len(before) < 2 or count < max(minimum, SPIKE_MINIMUM):
            continue
        mean = float(np.mean(before))
        scale = max(float(np.std(before)), float(np.sqrt(mean)), 1.0)
        if count >= 2 * mean and (count - mean) / scale >= z_threshold:
            found.append(i)
    return found


def _kept_and_periods(snapshot, period, location, service, severity):
    events = {r["id"]: r for r in snapshot["events"]}
    ai = {r["event_id"]: r for r in snapshot["ai_results"]}
    kept = {
        key: date.fromisoformat(str(r["event_date"]))
        for key, r in events.items()
        if keep(r, ai.get(key), location, service, severity)
    }
    # Always the whole workspace's date range, so a filter never hides the
    # last weeks; they show as zeros instead.
    every = [date.fromisoformat(str(r["event_date"])) for r in events.values()]
    periods = _periods(min(every), max(every), period) if every else []
    return events, ai, kept, periods


def _theme_areas(snapshot, events):
    text_of = lambda key: (events.get(key) or {}).get("event_comments", "")
    return {t["theme_id"]: describe(t, text_of) for t in snapshot["themes"]}


def theme_trends(snapshot, settings, period="week", location="", service="", severity="", theme_id=""):
    events, ai, kept, periods = _kept_and_periods(snapshot, period, location, service, severity)
    themes = {t["theme_id"]: t for t in snapshot["themes"]}
    if theme_id:
        themes = {k: v for k, v in themes.items() if k == theme_id}
    if not kept:
        return dict(period=period, periods=[], overall=[], themes=[], areas=[], report_count=0, unthemed=[])
    labels = _theme_areas(snapshot, events)
    index = {p: i for i, p in enumerate(periods)}
    members = defaultdict(Counter)
    in_any = set()
    area_events = defaultdict(set)
    for row in snapshot["event_themes"]:
        key = row["event_id"]
        if key not in kept:
            continue
        in_any.add(key)
        if row["theme_id"] in themes:
            members[row["theme_id"]][index[period_start(kept[key], period)]] += 1
            area_events[labels[row["theme_id"]]["area"]].add(key)
    unthemed = Counter(
        index[period_start(d, period)] for key, d in kept.items() if key not in in_any
    )
    overall = Counter(index[period_start(d, period)] for d in kept.values())
    rows = []
    for key, theme in themes.items():
        counts = [members[key][i] for i in range(len(periods))]
        if not sum(counts):
            continue
        found = spikes(counts, settings.minimum_event_count, settings.z_score_threshold)
        rows.append(dict(theme_id=key, name=theme["name"], counts=counts, total=sum(counts),
                         spikes=found, **labels[key]))
    rows.sort(key=lambda r: (-r["total"], r["name"]))
    # Areas count each report once, however many of the area's themes it is in.
    areas = []
    order = list(AREAS) + [OTHER]
    for area, keys in area_events.items():
        per = Counter(index[period_start(kept[k], period)] for k in keys)
        counts = [per[i] for i in range(len(periods))]
        areas.append(dict(
            area=area, counts=counts, total=len(keys),
            spikes=spikes(counts, settings.minimum_event_count, settings.z_score_threshold),
            theme_count=sum(r["area"] == area for r in rows),
        ))
    areas.sort(key=lambda a: (-a["total"], order.index(a["area"])))
    return dict(
        period=period,
        periods=[p.isoformat() for p in periods],
        overall=[overall[i] for i in range(len(periods))],
        themes=rows,
        areas=areas,
        report_count=len(kept),
        # Reports close to no theme: newer reports often are until themes are
        # updated, which would otherwise look like every theme falling.
        unthemed=[unthemed[i] for i in range(len(periods))],
    )


def _excerpt(text, limit=260):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(".,;:") + "…"


def cell_reports(snapshot, period, start, location="", service="", severity="",
                 theme_id="", area="", row="", limit=200):
    """The reports behind one number in the theme table: one theme, one area,
    every report ("all") or reports in no theme ("unthemed"), for one period,
    with the same filters as the table."""
    events, ai, kept, _ = _kept_and_periods(snapshot, period, location, service, severity)
    first = date.fromisoformat(start)
    in_period = {k for k, d in kept.items() if period_start(d, period) == first}
    if row == "all":
        chosen = in_period
    elif row == "unthemed":
        chosen = in_period - {m["event_id"] for m in snapshot["event_themes"]}
    elif theme_id:
        chosen = {m["event_id"] for m in snapshot["event_themes"]
                  if m["theme_id"] == theme_id and m["event_id"] in in_period}
    elif area:
        labels = _theme_areas(snapshot, events)
        chosen = {m["event_id"] for m in snapshot["event_themes"]
                  if m["event_id"] in in_period and labels.get(m["theme_id"], {}).get("area") == area}
    else:
        chosen = set()
    return _report_list([events[k] for k in chosen], ai, limit)


def _report_list(records, ai, limit=200):
    """Short report rows for a pop-up list, most urgent first."""
    items = []
    for r in records:
        result = ai.get(r["id"]) or {}
        severity_result = result.get("severity") or {}
        items.append(dict(
            id=r["id"],
            event_id=r.get("event_id"),
            event_date=str(r.get("event_date")),
            location_name=r.get("location_name") or "",
            encounter_service=r.get("encounter_service") or "",
            grade=severity_result.get("grade"),
            harm_probability=severity_result.get("harm_probability_calibrated"),
            priority=bool(severity_result.get("priority_flag")) or bool(result.get("safety_flags")),
            snippet=_excerpt(r.get("event_comments")),
        ))
    items.sort(key=lambda i: (not i["priority"], -(i["harm_probability"] or 0), i["event_date"]))
    return dict(total=len(items), items=items[:limit])


def medication_table(snapshot, group="location", severity="", min_count=3, ratio=2.0):
    """Medication counts per department, flagged where a drug is unusually common.

    "Unusually common" compares the drug's share of that department's
    medication reports with its share across all departments. It points at
    where to look, not at over-prescribing itself: report counts depend on how
    much each unit orders and how often it reports.
    """
    field = GROUP_FIELDS[group]
    ai = {r["event_id"]: r for r in snapshot["ai_results"]}
    by_group, overall, harmed = defaultdict(Counter), Counter(), defaultdict(Counter)
    for record in snapshot["events"]:
        if not keep(record, ai.get(record["id"]), severity=severity):
            continue
        names = [n for n in medications(record) if not n.startswith("unknown")]
        department = str(record.get(field) or "").strip()
        if not names or not department or department.lower() in {"none", "nan"}:
            continue
        for name in names:
            by_group[department][name] += 1
            overall[name] += 1
            if _bucket(ai.get(record["id"])) in ("some", "serious"):
                harmed[department][name] += 1
    total = sum(overall.values())
    departments = []
    for department, counts in by_group.items():
        size = sum(counts.values())
        rows = []
        for name, count in counts.most_common():
            share, base = count / size, overall[name] / total
            rows.append(
                dict(
                    medication=name,
                    count=count,
                    harm_count=harmed[department][name],
                    share=share,
                    overall_share=base,
                    ratio=share / base,
                    unusual=count >= min_count
                    and share / base >= ratio
                    and size > count
                    and not name.startswith("unknown"),
                )
            )
        departments.append(dict(name=department, report_count=size, medications=rows))
    departments.sort(key=lambda d: (-sum(r["unusual"] for r in d["medications"]), -d["report_count"]))
    return dict(
        group=group,
        medication_report_count=total,
        departments=departments,
        overall=[dict(medication=n, count=c) for n, c in overall.most_common()],
        rule=f"Flagged when a drug's share of a department's medication reports is at least {ratio:g} times its hospital-wide share, with {min_count} or more reports.",
    )


def medication_reports(snapshot, group="location", severity="", department="", medication=""):
    """The reports behind one medication count: one drug, optionally in one department."""
    field = GROUP_FIELDS[group]
    ai = {r["event_id"]: r for r in snapshot["ai_results"]}
    chosen = []
    for record in snapshot["events"]:
        if not keep(record, ai.get(record["id"]), severity=severity):
            continue
        if department and str(record.get(field) or "").strip() != department:
            continue
        if medication and medication not in medications(record):
            continue
        chosen.append(record)
    return _report_list(chosen, ai)
