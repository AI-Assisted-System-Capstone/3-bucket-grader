import unittest
from types import SimpleNamespace

from backend.insights import medication_table, spikes, theme_trends

SETTINGS = SimpleNamespace(minimum_event_count=3, z_score_threshold=2)


def event(key, day, location="NICU", service="PEDS", med=""):
    return dict(id=key, event_date=day, location_name=location, encounter_service=service,
                prescribed_medication=med)


def ai(key, bucket):
    grade = {"none": "C", "some": "E", "serious": "H"}[bucket]
    return dict(event_id=key, severity=dict(bucket=bucket, grade=grade))


class InsightTests(unittest.TestCase):
    def test_spike_rule(self):
        self.assertEqual(spikes([1, 1, 1, 1, 8], 3, 2), [4])
        self.assertEqual(spikes([1, 1, 1, 3], 3, 2), [])  # 1 -> 3 is noise, below 5 reports
        self.assertEqual(spikes([6, 7, 6, 10], 3, 2), [])  # up, but not double the baseline
        self.assertEqual(spikes([9], 3, 2), [])  # no history to compare against

    def test_theme_trends_monthly_with_filters(self):
        snap = dict(
            events=[event("a", "2024-08-03"), event("b", "2024-08-20"),
                    event("c", "2024-10-02", location="OR")],
            ai_results=[ai("a", "serious"), ai("b", "none"), ai("c", "serious")],
            themes=[dict(theme_id="t1", name="Pump alarms")],
            event_themes=[dict(event_id=k, theme_id="t1") for k in "abc"],
        )
        out = theme_trends(snap, SETTINGS, "month")
        self.assertEqual(out["periods"], ["2024-08-01", "2024-09-01", "2024-10-01"])
        self.assertEqual(out["themes"][0]["counts"], [2, 0, 1])  # empty month filled with 0
        self.assertEqual(out["overall"], [2, 0, 1])
        harm = theme_trends(snap, SETTINGS, "month", severity="harm")
        self.assertEqual(harm["report_count"], 2)
        nicu = theme_trends(snap, SETTINGS, "week", location="nicu")
        self.assertEqual(nicu["report_count"], 2)
        self.assertEqual(theme_trends(snap, SETTINGS, location="nowhere")["periods"], [])

    def test_medication_flags_unusual_department_share(self):
        events = [event(f"n{i}", "2024-08-01", "NICU", med="insulin") for i in range(4)]
        events += [event(f"o{i}", "2024-08-01", "OR", med="cefazolin") for i in range(20)]
        events += [event("o-ins", "2024-08-01", "OR", med="insulin"),
                   event("n-cef", "2024-08-01", "NICU", med="cefazolin"),
                   event("blank", "2024-08-01", "OR")]
        out = medication_table(dict(events=events, ai_results=[ai("n0", "some")]))
        self.assertEqual(out["medication_report_count"], 26)  # blank-medication report skipped
        nicu = next(d for d in out["departments"] if d["name"] == "NICU")
        insulin = next(r for r in nicu["medications"] if r["medication"] == "insulin")
        self.assertTrue(insulin["unusual"])
        self.assertEqual(insulin["harm_count"], 1)
        self.assertEqual(out["departments"][0]["name"], "NICU")  # flagged departments first
        orow = next(d for d in out["departments"] if d["name"] == "OR")
        self.assertFalse(any(r["unusual"] for r in orow["medications"]))


if __name__ == "__main__":
    unittest.main()
