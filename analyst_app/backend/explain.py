"""Plain-language facts pulled from a report, and why two reports were linked.

Everything here is keyword rules over intake fields, not a trained model, so the
app labels it that way. The rules only read fields an analyst has at intake
(narrative, location, service, medication fields), never review-time fields.
"""

import re
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MEDICATION_FIELDS = ("prescribed_medication", "administered_medication", "suspect_medication")

# (label, pattern). A factor is "found" when its pattern matches the narrative.
FACTOR_RULES = [
    ("Handoff or transfer", r"\bhand ?offs?\b|\bhanded off\b|\btransferr?(ed|ing)? (from|to)\b|\bshift change\b|\bsign-?out\b"),
    ("Communication gap", r"\bnot (communicated|informed|notified|relayed)\b|\bmiscommunicat|\bmisunderst|\bunclear (order|instruction)|\bverbal order\b|\bwas not aware\b"),
    ("Documentation or data entry", r"\btranscri(bed|ption)\b|\bdata entry\b|\bdocumented incorrectly\b|\bincorrect(ly)? (documented|entered|recorded)\b|\bentered (incorrectly|in error)\b|\bcharting\b"),
    ("Order entry or wrong order", r"\border (entry|set)\b|\bwrong order\b|\bordered (in error|incorrectly)\b|\bduplicate order\b|\bCPOE\b"),
    ("Labeling or specimen handling", r"\bmislabel|\bunlabel|\blabel(ed|ing)? (error|incorrect)|\bspecimen\b|\brequisition\b|\bhemoly[sz]"),
    ("Patient identification", r"\bwrong patient\b|\bpatient identif|\bID band\b|\bwristband\b|\btwo identifiers\b|\bsimilar names?\b"),
    ("Equipment or device", r"\bpump\b|\bmonitor(ing)? (failed|malfunction|alarm)|\bmalfunction|\bdevice\b|\bequipment\b|\bscanner\b|\bbattery\b|\bcatheter\b"),
    ("Alarm or alert", r"\balarms?\b|\b(system|best practice|pop-?up|drug|allergy) alerts?\b|\balerts? (fired|triggered|was overridden)\b|\bsilenced\b"),
    ("Barcode scanning", r"\bbar ?code\b|\bscann(ed|ing)\b|\bBCMA\b"),
    ("Dose or rate", r"\bwrong dose\b|\bdos(e|ing) (error|discrepancy)|\bdouble dose\b|\boverdose\b|\bunderdose\b|\binfusion rate\b|\brate was\b|\bmg/kg\b|\bdecimal\b"),
    ("Look-alike or sound-alike", r"\blook-?alike\b|\bsound-?alike\b|\bsimilar packaging\b|\bLASA\b"),
    ("Allergy", r"\ballerg"),
    ("Staffing or workload", r"\bshort-?staffed\b|\bstaffing\b|\bworkload\b|\bhigh census\b|\bbusy\b|\bfloat nurse\b|\bunderstaffed\b"),
    ("Delay in care", r"\bdelay(ed|s)?\b|\bwait(ed|ing)? (for|over)\b|\blate\b"),
    ("Policy or procedure not followed", r"\bpolicy\b|\bprotocol (was )?not followed\b|\bwithout (a |an )?(order|verification|double check)|\bbypassed\b|\boverrid(e|den)\b|\b(identity )?verification (was )?skipped\b"),
    ("Patient left or fell", r"\bfell\b|\bfall\b|\bfound on the floor\b|\bleft (the )?(unit|area|ED) without\b|\beloped?\b|\bunaccompanied\b|\bwithout staff accompaniment\b"),
    ("Caught before reaching patient", r"\b(identified|caught|noticed|detected|discovered|intercepted) (prior to|before)\b|\bbefore (it was )?(administered|given|any clinical)\b|\bnear miss\b"),
]
_FACTORS = [(label, re.compile(pattern, re.I)) for label, pattern in FACTOR_RULES]

_EXTRA_STOP = {
    "patient", "patients", "noted", "staff", "time", "unit", "report", "reported",
    "event", "care", "team", "also", "subsequently", "immediately", "following",
    "prior", "identified", "observed", "notified", "provided", "additional", "including",
    "made", "remained", "approximately", "during", "routine", "nurse", "nursing",
    "physician", "would", "could", "appeared", "process", "confirmed", "required",
    "within", "upon", "shortly", "still", "however", "further", "based", "taken",
}
_STOP = ENGLISH_STOP_WORDS | _EXTRA_STOP
_WORD = re.compile(r"[a-z][a-z-]{3,}")


# Safety net, not a model: reports that mention a death or cardiac arrest are
# always reviewed first, whatever the severity model says. On the 80,000-report
# synthetic set the death phrases match 296 reports, including 155 of the 167
# grade I (death) reports.
SAFETY_RULES = [
    ("Mentions a death", r"\b(died|death|deceased|passed away|fatal(ity)?|pronounced dead|time of death)\b|\b(patient|pt) expired\b"),
    ("Mentions cardiac arrest", r"\bno rosc\b|\bcardiac arrest\b|\bchest compressions\b"),
]
_SAFETY = [(label, re.compile(pattern, re.I)) for label, pattern in SAFETY_RULES]


@lru_cache(maxsize=100_000)
def _safety(text):
    return tuple(label for label, pattern in _SAFETY if pattern.search(text))


def safety_flags(text):
    # Cached: every list view ranks every report, so this runs often.
    return list(_safety(text or ""))


def medications(record):
    """Distinct medication names on the report, case-folded."""
    names = []
    for field in MEDICATION_FIELDS:
        value = str(record.get(field) or "").strip()
        if value and value.lower() not in {"none", "nan"} and value.lower() not in names:
            names.append(value.lower())
    return names


def contributing_factors(text):
    return [label for label, pattern in _FACTORS if pattern.search(text or "")]


def key_terms(text):
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP and not w.endswith("-")}


def _same(a, b):
    a, b = str(a or "").strip(), str(b or "").strip()
    return bool(a) and a.lower() not in {"none", "nan"} and a.lower() == b.lower()


def _label(code_or_label):
    return str(code_or_label or "").strip()


def link_reasons(source, match, source_event_type="", match_event_type=""):
    """Why `match` was suggested for `source`, as short sentences.

    `source` may be a stored report or just {"event_comments": query} for a
    free-text search. The similarity score itself is always the first reason
    the frontend shows; these are the concrete overlaps behind it.
    """
    reasons = []
    shared_meds = [m for m in medications(source) if m in medications(match)]
    if shared_meds:
        reasons.append("Same medication: " + ", ".join(shared_meds))
    elif not medications(source):
        words = key_terms(source.get("event_comments"))
        named = [m for m in medications(match) if words & set(re.findall(r"[a-z][a-z-]{3,}", m))]
        if named:
            reasons.append("Lists the medication you searched for: " + ", ".join(named))
    if _same(source_event_type, match_event_type):
        reasons.append("Same suggested event type: " + _label(source_event_type))
    if _same(source.get("location_name"), match.get("location_name")):
        reasons.append("Same location: " + proper_name(match["location_name"]))
    if _same(source.get("encounter_service"), match.get("encounter_service")):
        reasons.append("Same service: " + proper_name(match["encounter_service"]))
    factors = [
        f
        for f in contributing_factors(source.get("event_comments"))
        if f in contributing_factors(match.get("event_comments"))
    ]
    if factors:
        reasons.append("Shared factors: " + ", ".join(factors))
    terms = sorted(key_terms(source.get("event_comments")) & key_terms(match.get("event_comments")))
    return reasons, terms[:8]


# Added to the 0-1 similarity when every typed word appears in a report.
KEYWORD_BOOST = 0.15
# Free-text searches: nonsense queries score up to ~0.30 against real reports,
# real queries' top matches 0.35+ (measured on the demo data).
MIN_SEARCH_SIMILARITY = 0.35


def searchable(record):
    """Lower-cased narrative plus medication names, for exact-word matching."""
    return " ".join([str(record.get("event_comments") or "")] + medications(record)).lower()


def snippet(text, limit=180):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0].rstrip(".,;:") + "…"


def enrich_matches(matches, source, db, source_event_type=""):
    """Add reasons, shared words, a snippet and the match's suggested grade."""
    enriched = []
    for match in matches:
        record = db.get("events", match["event_id"]) or {}
        ai = db.get("ai_results", match["event_id"]) or {}
        severity = ai.get("severity") or {}
        event_type = (ai.get("event_type") or {}).get("event_type_label", "")
        reasons, terms = link_reasons(source, record, source_event_type, event_type)
        enriched.append(
            dict(
                match,
                reasons=reasons,
                shared_terms=terms,
                snippet=snippet(record.get("event_comments")),
                encounter_service=record.get("encounter_service") or "",
                grade=severity.get("grade"),
                harm_probability=severity.get("harm_probability_calibrated"),
                event_type_label=event_type,
            )
        )
    return enriched


_ACRONYMS = {"ED", "ENT", "GI", "GYN", "HVI", "ICU", "IV", "MG", "MICU", "NCCU", "NICU",
             "OB", "OR", "PACU", "PCU", "PICU", "PSCI", "SICU", "SIMCU", "MIMCU", "PIMCU"}


def proper_name(name):
    """All-capitals names ("INTERNAL MEDICINE") in normal case for display;
    mixed-case names are left as written."""
    name = str(name or "")
    if name != name.upper() or not re.search(r"[A-Z]{4}", name):
        return name
    parts = re.split(r"(\s+|/|-)", name.lower())
    return "".join(
        p.upper() if p.upper() in _ACRONYMS
        else p if p in {"and", "of", "the", "for", "in"}
        else p[:1].upper() + p[1:]
        for p in parts
    )
