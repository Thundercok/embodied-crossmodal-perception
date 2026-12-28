import json
from pathlib import Path
import subprocess
import sys
import unittest

from ecp.profiles import ImpairmentProfile, allowed_modalities

ROOT = Path(__file__).resolve().parents[1]


class TestParityAndAblations(unittest.TestCase):
    def test_parity_vectors_json_matches_python_profiles(self) -> None:
        vec_path = ROOT / "android" / "app" / "src" / "test" / "resources" / "parity_vectors.json"
        self.assertTrue(vec_path.exists(), f"Missing {vec_path}")
        data = json.loads(vec_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], "ecp-v0.3-parity-1")
        for prof in ImpairmentProfile:
            expected = sorted(m.value for m in allowed_modalities(prof))
            self.assertEqual(data["profiles"][prof.value], expected)
        self.assertEqual(len(data["one_euro"]), 6)
        self.assertEqual(len(data["kalman_approach"]), 8)
        self.assertEqual(len(data["intent_router"]), 7)

    def test_qai_hub_profiler_dry_run_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "profile_snapdragon_qaihub.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("DRY-RUN", proc.stdout)
        self.assertIn("w8a8", proc.stdout)
        self.assertIn("w8a16", proc.stdout)
