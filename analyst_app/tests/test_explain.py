import unittest

from backend.batches import review_order, review_tier
from backend.explain import (
    contributing_factors,
    safety_flags,
    enrich_matches,
    link_reasons,
    medications,
    snippet,
)


class FakeDB:
    def __init__(self, tables):
        self.tables = tables

    def get(self, table, key):
        return self.tables.get(table, {}).get(key)


class ExplainTests(unittest.TestCase):
    def test_factors_found_and_false_hits_avoided(self):
        text = (
            "During handoff the infusion pump alarm was silenced. The wrong dose "
            "was caught before it was administered."
        )
        found = contributing_factors(text)
        for label in ("Handoff or transfer", "Equipment or device", "Alarm or alert",
                      "Dose or rate", "Caught before reaching patient"):
            self.assertIn(label, found)
        # "alert and oriented" is a patient state, not an alarm; bypass surgery is not a policy breach
        self.assertNotIn("Alarm or alert", contributing_factors("The patient was alert and oriented."))
        self.assertNotIn(
            "Policy or procedure not followed",
            contributing_factors("The cardiopulmonary bypass circuit stopped displaying flow."),
        )
        self.assertEqual(contributing_factors(""), [])

    def test_medications_skip_blanks_and_duplicates(self):
        record = dict(prescribed_medication="HYDROmorphone", administered_medication="hydromorphone",
                      suspect_medication="None")
        self.assertEqual(medications(record), ["hydromorphone"])

    def test_link_reasons(self):
        a = dict(event_comments="Insulin pump alarm during handoff in the unit",
                 prescribed_medication="insulin lispro", location_name="NICU",
                 encounter_service="PEDIATRICS")
        b = dict(event_comments="Pump alarm went off at handoff; insulin held",
                 prescribed_medication="Insulin Lispro", location_name="nicu",
                 encounter_service="CARDIOLOGY")
        reasons, terms = link_reasons(a, b, "Medication error", "Medication error")
        self.assertIn("Same medication: insulin lispro", reasons)
        self.assertIn("Same suggested event type: Medication error", reasons)
        self.assertIn("Same location: nicu", reasons)
        self.assertFalse(any(r.startswith("Same service") for r in reasons))
        self.assertTrue(any(r.startswith("Shared factors") for r in reasons))
        self.assertIn("insulin", terms)
        self.assertNotIn("patient", terms)

    def test_free_text_query_has_no_field_reasons(self):
        reasons, terms = link_reasons({"event_comments": "barcode scanner failed"},
                                      dict(event_comments="the barcode scanner failed again",
                                           location_name="OR"))
        self.assertEqual(reasons, ["Shared factors: Equipment or device, Barcode scanning"])
        self.assertEqual(terms, ["barcode", "failed", "scanner"])

    def test_safety_rule_puts_deaths_first(self):
        self.assertEqual(safety_flags("Code called, no ROSC. Death confirmed."),
                         ["Mentions a death", "Mentions cardiac arrest"])
        # expired medication is not a death
        self.assertEqual(safety_flags("An expired vial was found in the med room."), [])
        low = dict(severity=dict(priority_flag=False, grade="D", triage_score_raw=0.1))
        high = dict(severity=dict(priority_flag=True, grade="E", triage_score_raw=0.99))
        self.assertEqual(review_tier(low, "Patient died overnight."), "immediate")
        self.assertEqual(review_tier(low, "Routine label fix."), "secondary")
        death = dict(ai=low, event_comments="Patient died overnight.")
        flagged = dict(ai=high, event_comments="Registration mismatch.")
        self.assertEqual(sorted([flagged, death], key=review_order)[0], death)

    def test_search_names_a_listed_medication(self):
        reasons, _ = link_reasons({"event_comments": "insulin overdose"},
                                  dict(event_comments="dose given", administered_medication="insulin lispro"))
        self.assertEqual(reasons[0], "Lists the medication you searched for: insulin lispro")

    def test_enrich_matches_adds_context(self):
        db = FakeDB({
            "events": {"m1": dict(event_comments="word " * 100, encounter_service="ED")},
            "ai_results": {"m1": dict(severity=dict(grade="E", harm_probability_calibrated=0.9),
                                      event_type=dict(event_type_label="Fall"))},
        })
        [row] = enrich_matches([dict(event_id="m1", similarity=0.8)], {"event_comments": "x"}, db)
        self.assertEqual((row["grade"], row["event_type_label"], row["encounter_service"]),
                         ("E", "Fall", "ED"))
        self.assertLessEqual(len(row["snippet"]), 180)
        self.assertTrue(row["snippet"].endswith("…"))
        # a match whose stored rows are gone still returns, just without context
        [missing] = enrich_matches([dict(event_id="gone", similarity=0.5)], {"event_comments": "x"}, db)
        self.assertIsNone(missing["grade"])
        self.assertEqual(snippet(None), "")


if __name__ == "__main__":
    unittest.main()
