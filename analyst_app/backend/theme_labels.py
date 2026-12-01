"""Plain-language context for a theme: the safety area it belongs to and an
example sentence from its reports.

A theme's name is its two most distinctive words ("Lbs, entered"), which
leaves readers guessing. The area groups 200-odd themes into a dozen
headings a safety team already uses, and the example shows what the reports
actually say ("OB pt weight entered in lbs field instead of kg.").

Areas are matched from the theme's keywords against fixed word lists below,
so the grouping is predictable and easy to adjust.
"""

import re

# Order is the order areas are listed in when counts tie.
AREAS = {
    "Medication": (
        "medication med meds dose doses dosing dosage antibiotic opioid penicillin vancomycin "
        "heparin insulin warfarin inr chemo pharmacy pharmacist reconciliation allergy urticaria "
        "administered administration vial infusion pca fentanyl patch narcotic ceftriaxone analgesic "
        "antihypertensive drug refill waste"
    ),
    "Lab & specimens": (
        "specimen specimens sample samples draw drawn redraw re-draw hemolyzed clotted cbc lab "
        "analyzer qc lis troponin electrolyte collected label barcode tube results"
    ),
    "Blood & transfusion": "transfusion blood product packed red plasma platelets crossmatch",
    "Patient ID & records": (
        "wristband registration demographic identification id consent form documentation chart "
        "signature entered lbs kg weight decimal value transcription print"
    ),
    "Orders, imaging & follow-up": (
        "ct imaging scan mri ultrasound x-ray radiology consult referral referred notification "
        "external scheduling appointment follow-up order orders contrast"
    ),
    "Lines, tubes & devices": (
        "iv line site catheter foley chest tube pump monitor device equipment probe oximeter cuff "
        "suction filter needle infiltration infiltrated dislodged disconnected nebulizer mask tray "
        "kit pole bag drain"
    ),
    "Surgery & procedures": (
        "pre-op post-op pacu surgery surgical sponge count retained craniotomy bronchoscopy "
        "procedure ortho orthopedic drape gynecologic laparoscopic cholecystectomy instrument"
    ),
    "Falls": "fall fell falls bed rails alarm assisted unassisted ambulating",
    "Skin & pressure injury": (
        "skin pressure injury sacrum sacral tear redness blistering adhesive friction wound dressing"
    ),
    "Deterioration & transfers": (
        "icu transferred transfer acuity hypotension hemodynamic respiratory oxygen arrest mental "
        "status deterioration fever chills tachypnea compartment"
    ),
    "Mother & baby": (
        "infant infants neonate neonatal nicu postpartum labor delivery uterine atony milk breast newborn"
    ),
    "Diet & nutrition": "diet dietary feed feeding formula npo meal nutrition",
    "Security & environment": (
        "security agitated aggressive violence water leak ceiling hygiene isolation cleaning "
        "environmental personal belongings"
    ),
    "IT & systems": "interface ehr workstation froze system downtime",
}
OTHER = "Other"
_WORDS = {area: set(words.split()) for area, words in AREAS.items()}
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def area_for(keywords):
    """The area whose word list matches the theme's keywords best; earlier
    (more distinctive) keywords count more."""
    scores = {}
    for rank, keyword in enumerate(k.lower() for k in keywords[:6]):
        weight = 1 / (1 + rank)
        parts = set(keyword.split()) | {keyword}
        for area, words in _WORDS.items():
            if parts & words:
                scores[area] = scores.get(area, 0) + weight
    if not scores:
        return OTHER
    order = list(AREAS)
    return max(scores, key=lambda a: (scores[a], -order.index(a)))


def example_for(keywords, texts, limit=140):
    """The sentence from the theme's most typical reports that uses the most
    of its keywords, or None when no sentence uses any."""
    words = [k.lower() for k in keywords[:6]]
    best = None
    for rank, text in enumerate(texts[:3]):
        for sentence in _SENTENCE.split(text or ""):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            low = sentence.lower()
            hits = sum(
                1 / (1 + j)
                for j, k in enumerate(words)
                if re.search(r"\b" + re.escape(k) + r"\b", low)
            )
            key = (hits, -rank, -abs(len(sentence) - 90))
            if hits and (best is None or key > best[0]):
                best = (key, sentence)
    if best is None:
        return None
    sentence = best[1]
    return sentence if len(sentence) <= limit else sentence[: limit - 3].rsplit(" ", 1)[0].rstrip(".,;:") + "…"


_cache = {}


def describe(theme, text_of):
    """{"area", "example"} for a theme. `text_of(event_id)` returns a report's
    narrative. Theme ids are content hashes, so the result is cached by id."""
    key = theme["theme_id"]
    if key not in _cache:
        texts = [text_of(i) or "" for i in theme.get("representative_event_ids", [])[:3]]
        _cache[key] = dict(
            area=area_for(theme.get("keywords", [])),
            example=example_for(theme.get("keywords", []), texts),
        )
    return _cache[key]
