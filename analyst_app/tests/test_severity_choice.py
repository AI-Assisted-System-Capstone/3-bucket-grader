import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend import services
from backend.config import Settings


class SeverityChoiceTests(unittest.TestCase):
    def choose(self, **overrides):
        with mock.patch.object(services.SeverityService, "load_model", return_value="tfidf"), \
             mock.patch.object(services.DistilBertSeverityService, "load_model", return_value="distilbert"):
            return services.load_severity(Settings(**overrides))

    def test_auto_uses_distilbert_only_when_its_files_exist(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.choose(distilbert_artifacts=folder), "tfidf")
            (Path(folder) / "config.json").write_text("{}")
            self.assertEqual(self.choose(distilbert_artifacts=folder), "distilbert")
            self.assertEqual(self.choose(distilbert_artifacts=folder, severity_model="tfidf"), "tfidf")

    def test_explicit_distilbert_is_honoured(self):
        self.assertEqual(self.choose(severity_model="distilbert", distilbert_artifacts="/missing"), "distilbert")


if __name__ == "__main__":
    unittest.main()
