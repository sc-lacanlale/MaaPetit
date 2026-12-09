"""Fail when a React screen hardcodes Chinese instead of using MXU i18n."""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "client" / "scripts" / "check-tsx-cjk.mjs"


class ClientTsxCjkTests(unittest.TestCase):
    def test_tsx_has_no_cjk_literals(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "node is required to scan client tsx files")
        result = subprocess.run(
            [node, str(CHECK)],
            cwd=ROOT / "client",
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
