import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import Settings


class HostingTests(unittest.TestCase):
    def client(self, **overrides):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings = Settings(
            database=str(Path(folder.name) / "db"), fixture_mode=True, embedding_backend="lexical",
            **overrides,
        )
        client = TestClient(create_app(settings), base_url="https://demo.example.org")
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def test_public_host_must_be_configured(self):
        self.assertEqual(self.client().get("/api/health").status_code, 400)
        self.assertEqual(self.client(public_host="demo.example.org").get("/api/health").status_code, 200)

    def test_password_gate(self):
        c = self.client(public_host="demo.example.org", access_password="s3cret", demo_notice="Synthetic")
        locked = c.get("/api/health")
        self.assertEqual(locked.status_code, 401)
        self.assertIn("Basic", locked.headers["www-authenticate"])
        self.assertEqual(c.get("/", auth=("anyone", "wrong")).status_code, 401)
        ok = c.get("/api/health", auth=("analyst", "s3cret"))
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["demo_notice"], "Synthetic")

    def test_public_origin_allowed_for_posts(self):
        c = self.client(public_host="demo.example.org")
        body = {"query": "pump alarm", "top_n": 3}
        self.assertNotEqual(c.post("/api/search", json=body, headers={"origin": "https://demo.example.org"}).status_code, 403)
        self.assertEqual(c.post("/api/search", json=body, headers={"origin": "https://evil.example"}).status_code, 403)

    def test_same_origin_requests_pass_on_any_port(self):
        c = self.client()
        c.base_url = "http://127.0.0.1:7861"
        same = c.get("/api/health", headers={"origin": "http://127.0.0.1:7861", "host": "127.0.0.1:7861"})
        self.assertEqual(same.status_code, 200)


class TutorialExportTests(unittest.TestCase):
    def test_lists_and_serves_only_files_in_the_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "day1.xlsx").write_bytes(b"PK fake")
            (Path(folder) / "notes.txt").write_text("not offered")
            settings = Settings(database=str(Path(folder) / "db"), fixture_mode=True,
                                embedding_backend="lexical", tutorial_dir=folder)
            with TestClient(create_app(settings)) as c:
                self.assertEqual([f["name"] for f in c.get("/api/tutorial-exports").json()], ["day1.xlsx"])
                self.assertEqual(c.get("/api/tutorial-exports/day1.xlsx").content, b"PK fake")
                self.assertEqual(c.get("/api/tutorial-exports/notes.txt").status_code, 404)
                self.assertEqual(c.get("/api/tutorial-exports/..%2Fdb").status_code, 404)


class SnapshotCacheTests(unittest.TestCase):
    def test_cache_refreshes_after_a_write(self):
        from backend.storage import Database
        with tempfile.TemporaryDirectory() as folder:
            db = Database(str(Path(folder) / "db"))
            self.assertEqual(db.snapshot("themes")["themes"], [])
            db.put("themes", "t1", {"theme_id": "t1"})
            self.assertEqual(db.snapshot("themes")["themes"], [{"theme_id": "t1"}])
            first = db.snapshot("themes")
            first["themes"].append("caller's own list")
            self.assertEqual(len(db.snapshot("themes")["themes"]), 1)


if __name__ == "__main__":
    unittest.main()
