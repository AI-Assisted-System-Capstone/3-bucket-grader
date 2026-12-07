"""Sign-in with Microsoft (OpenID Connect), against a fake Microsoft.

The fake answers the discovery, key and token requests the app makes and
signs ID tokens with its own RSA key, so the app's real checks (signature,
issuer, audience, nonce, state) all run.
"""

import json
import tempfile
import time
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from authlib.jose import JsonWebKey, jwt
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import Settings

ISSUER = "https://login.fake-microsoft.test/tenant-123/v2.0"
CLIENT_ID = "client-abc"


class FakeMicrosoft:
    def __init__(self, user=None):
        self.key = JsonWebKey.generate_key("RSA", 2048, is_private=True, options={"kid": "k1"})
        self.user = user or {"name": "Dana Reviewer", "preferred_username": "dana@psuhealth.example", "oid": "oid-1"}
        self.nonce = None
        self.tamper = False

    def handle(self, request):
        path = request.url.path
        if path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(200, json={
                "issuer": ISSUER,
                "authorization_endpoint": ISSUER + "/authorize",
                "token_endpoint": ISSUER + "/token",
                "jwks_uri": ISSUER + "/keys",
                "end_session_endpoint": ISSUER + "/logout",
                "id_token_signing_alg_values_supported": ["RS256"],
            })
        if path.endswith("/keys"):
            return httpx.Response(200, json={"keys": [self.key.as_dict(is_private=False)]})
        if path.endswith("/token"):
            form = parse_qs(request.content.decode())
            assert form["code"] == ["good-code"] and form.get("code_verifier"), form
            now = int(time.time())
            claims = dict(iss=ISSUER, aud=CLIENT_ID, sub="sub-1", iat=now, exp=now + 600,
                          nonce="wrong" if self.tamper else self.nonce, **self.user)
            token = jwt.encode({"alg": "RS256", "kid": "k1"}, claims, self.key).decode()
            return httpx.Response(200, json={"access_token": "at", "token_type": "Bearer",
                                             "expires_in": 600, "id_token": token})
        return httpx.Response(404)


class SignInTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.fake = FakeMicrosoft()
        settings = Settings(
            database=str(Path(folder.name) / "db"), fixture_mode=True, embedding_backend="lexical",
            oidc_client_id=CLIENT_ID, oidc_client_secret="secret",
            oidc_metadata_url=ISSUER + "/.well-known/openid-configuration",
            session_secret="test-secret",
        )
        app = create_app(settings, oidc_transport=httpx.MockTransport(self.fake.handle))
        self.c = TestClient(app, follow_redirects=False)
        self.c.__enter__()
        self.addCleanup(self.c.__exit__, None, None, None)

    def sign_in(self, start="/dashboard"):
        to_login = self.c.get(start)
        self.assertEqual(to_login.status_code, 307 if to_login.status_code == 307 else 302)
        to_ms = self.c.get(to_login.headers["location"])
        query = parse_qs(urlparse(to_ms.headers["location"]).query)
        self.assertTrue(to_ms.headers["location"].startswith(ISSUER + "/authorize"))
        self.assertEqual(query["redirect_uri"], ["http://testserver/auth/callback"])
        self.assertEqual(query["code_challenge_method"], ["S256"])
        self.fake.nonce = query["nonce"][0]
        return self.c.get("/auth/callback", params={"code": "good-code", "state": query["state"][0]})

    def add_report(self):
        body = {"event_id": "SYN-1", "event_date": "2024-10-01", "event_comments": "Patient fell near bed.",
                "location_name": "4 West", "encounter_service": "Medicine"}
        return self.c.post("/api/events", json=body).json()["id"]

    def test_everything_needs_sign_in(self):
        self.assertEqual(self.c.get("/api/health").status_code, 401)
        page = self.c.get("/worklist?view=new")
        self.assertIn(page.status_code, (302, 307))
        self.assertEqual(page.headers["location"], "/auth/login?next=/worklist%3Fview%3Dnew")

    def test_sign_in_returns_to_the_page_and_shows_who(self):
        back = self.sign_in("/search")
        self.assertEqual(back.headers["location"], "/search")
        me = self.c.get("/api/me").json()
        self.assertTrue(me["auth_enabled"])
        self.assertEqual(me["user"]["name"], "Dana Reviewer")
        self.assertEqual(me["user"]["email"], "dana@psuhealth.example")
        self.assertEqual(me["activity"][0]["action"], "Signed in")

    def test_decisions_and_views_record_the_reviewer(self):
        self.sign_in()
        key = self.add_report()
        self.c.get(f"/api/events/{key}")
        saved = self.c.post(f"/api/events/{key}/feedback", json={"grade": "E", "event_type_code": "FALL"}).json()
        self.assertEqual(saved["actor"], "dana@psuhealth.example")
        self.assertEqual(saved["reviewer_name"], "Dana Reviewer")
        report = self.c.get(f"/api/events/{key}").json()
        self.assertEqual(report["analyst_decisions"][0]["reviewer_name"], "Dana Reviewer")
        log = self.c.app.state.db.all("audit_log")
        mine = [(a["action"], a["subject_id"]) for a in log if a["actor"] == "dana@psuhealth.example"]
        self.assertIn(("event.viewed", key), mine)
        self.assertIn(("analyst.decision_recorded", key), mine)
        self.assertIn(("event.created", key), mine)
        # No report text or names in the log, only IDs and who.
        self.assertNotIn("fell", json.dumps(log))
        me = self.c.get("/api/me").json()
        self.assertEqual(me["review_count"], 1)
        self.assertEqual(me["reviews"][0]["event_id"], key)
        self.assertEqual(me["reviews"][0]["title"], "2024-10-01 · 4 West")

    def test_profile_shows_ten_newest_and_all_reviews_are_searchable(self):
        self.sign_in()
        units = ["4 West", "ICU", "5 East"]
        for i in range(12):
            body = {"event_id": f"SYN-{i}", "event_date": f"2024-10-{i + 1:02d}", "location_name": units[i % 3],
                    "event_comments": "Synthetic report for review history."}
            key = self.c.post("/api/events", json=body).json()["id"]
            self.c.post(f"/api/events/{key}/feedback", json={"grade": "C", "event_type_code": "O"})
        me = self.c.get("/api/me").json()
        self.assertEqual(me["review_count"], 12)
        self.assertEqual(len(me["reviews"]), 10)
        self.assertEqual(me["reviews"][0]["title"], "2024-10-12 · 5 East")  # newest first
        everything = self.c.get("/api/me/reviews").json()
        self.assertEqual((everything["total"], len(everything["matches"])), (12, 12))
        icu = self.c.get("/api/me/reviews", params={"q": "icu"}).json()["matches"]
        self.assertEqual(len(icu), 4)
        self.assertTrue(all("ICU" in r["title"] for r in icu))
        self.assertEqual(len(self.c.get("/api/me/reviews", params={"q": "2024-10-03 · 4"}).json()["matches"]), 0)
        self.assertEqual(len(self.c.get("/api/me/reviews", params={"q": "2024-10-02 · ICU"}).json()["matches"]), 1)

    def test_sign_out_ends_the_session_and_microsofts(self):
        self.sign_in()
        out = self.c.get("/auth/logout")
        self.assertTrue(out.headers["location"].startswith(ISSUER + "/logout?post_logout_redirect_uri="))
        self.assertEqual(self.c.get("/api/me").status_code, 401)
        self.assertEqual(self.c.get("/auth/signed-out").status_code, 200)

    def test_forged_or_replayed_sign_in_is_refused(self):
        to_ms = self.c.get(self.c.get("/dashboard").headers["location"])
        state = parse_qs(urlparse(to_ms.headers["location"]).query)["state"][0]
        self.assertEqual(self.c.get("/auth/callback", params={"code": "good-code", "state": "forged"}).status_code, 400)
        self.fake.tamper = True  # ID token with the wrong nonce
        self.assertEqual(self.c.get("/auth/callback", params={"code": "good-code", "state": state}).status_code, 400)
        self.assertEqual(self.c.get("/api/me").status_code, 401)

    def test_microsoft_error_is_shown(self):
        r = self.c.get("/auth/callback", params={"error": "access_denied",
                                                 "error_description": "User is not assigned to this app."})
        self.assertEqual(r.status_code, 401)
        self.assertIn("not assigned", r.text)

    def test_return_address_stays_on_this_site(self):
        self.assertEqual(self.sign_in("/").headers["location"], "/")
        to_ms = self.c.get("/auth/login", params={"next": "//evil.example/steal"})
        query = parse_qs(urlparse(to_ms.headers["location"]).query)
        self.fake.nonce = query["nonce"][0]
        back = self.c.get("/auth/callback", params={"code": "good-code", "state": query["state"][0]})
        self.assertEqual(back.headers["location"], "/")


class SignInOffTests(unittest.TestCase):
    def test_local_app_needs_no_sign_in(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(database=str(Path(folder) / "db"), fixture_mode=True, embedding_backend="lexical")
            with TestClient(create_app(settings)) as c:
                self.assertEqual(c.get("/api/health").status_code, 200)
                me = c.get("/api/me").json()
                self.assertFalse(me["auth_enabled"])
                self.assertIsNone(me["user"])
                self.assertEqual(c.get("/auth/login").status_code, 200)  # just the page, no sign-in routes


if __name__ == "__main__":
    unittest.main()
