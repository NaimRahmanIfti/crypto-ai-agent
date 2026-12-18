import json
import subprocess
import sys
import unittest
from pathlib import Path

from scripts.pilot_preflight import blockers

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pilot_preflight.py"
ENV = {"QUANT_PUBLIC_ORIGIN": "https://pilot.example.org", "ALLOWED_HOSTS": "pilot.example.org", "SECURE_COOKIES": "1",
       "QUANT_PAPER_AUTOSTART": "0"}
REVIEW = {
    "sources": {"venue": {"approved": True, "reference": "DATA-1"}},
    "inventory_complete": True,
    "legal": {"approved": True, "reference": "LAW-2"},
    "config_keys": ["budget", "paper_costs.crypto.fee_bps"],
    "config_secret_free": True,
    "https_proxy": True,
    "tenant_isolation": True,
    "research_only": True,
}


def run_cli(data=None):
    return subprocess.run(
        [sys.executable, "-IB", str(SCRIPT)] + ([] if data is None else ["--stdin"]),
        input=data or "", env=ENV, capture_output=True, text=True, timeout=5,
    )


class PilotPreflightTests(unittest.TestCase):
    def test_cli(self):
        self.assertEqual(run_cli().returncode, 1)
        result = run_cli(json.dumps(REVIEW))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_each_field_required(self):
        for key in REVIEW:
            with self.subTest(key=key):
                partial = REVIEW.copy()
                del partial[key]
                self.assertTrue(blockers(partial, ENV))
                for value in (False, 1, "true", None):
                    self.assertTrue(blockers({**REVIEW, key: value}, ENV))

    def test_partial_or_unverified_approvals(self):
        for record in ({}, {"approved": True}, {"approved": 1, "reference": "LAW-1"},
                       {"approved": True, "reference": "pending"}):
            sources = {**REVIEW["sources"], "news": record}
            self.assertTrue(blockers({**REVIEW, "sources": sources}, ENV))
            self.assertTrue(blockers({**REVIEW, "legal": record}, ENV))
        self.assertTrue(blockers({**REVIEW, "sources": {}}, ENV))

    def test_config_risk(self):
        for keys in ([], ["unreviewed"], [None], ["provider.api_KEY"], ["access-token"], ["Password"],
                     ["db.secret"], ["broker.credential"], ["clientAuth"]):
            self.assertTrue(blockers({**REVIEW, "config_keys": keys}, ENV))

    def test_insecure_deployment(self):
        self.assertEqual(len(blockers(REVIEW, {})), 4)
        for key, bad in (("SECURE_COOKIES", "0"), ("QUANT_PAPER_AUTOSTART", "1")):
            self.assertTrue(blockers(REVIEW, {**ENV, key: bad}))
        for host in ("*", "localhost", "127.0.0.1", "0.0.0.0", "pilot.org,*",
                     "https://pilot.org", "pilot.org,", "pilot.org:80"):
            self.assertTrue(blockers(REVIEW, {**ENV, "ALLOWED_HOSTS": host}))

    def test_bad_input_and_redaction(self):
        for data in ('{"marker":', '{"marker":1,"marker":2}', '[]', ' ' * 65537):
            result = run_cli(data)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("marker", result.stdout + result.stderr)
        result = run_cli(json.dumps({**REVIEW, "marker": "dummy-marker"}))
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("marker", result.stdout + result.stderr)
