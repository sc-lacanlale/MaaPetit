"""Embedded-Python support: the maafw DLL lookup and the embedded.py launcher."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from _support import TOOL_DIR

from maapetit_mcp import __version__, use_app_maafw

LAUNCHER = TOOL_DIR / "embedded.py"


def launch(*args: str, python_flags: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    return subprocess.run([sys.executable, *python_flags, str(LAUNCHER), *args], capture_output=True, text=True,
                          cwd=tempfile.gettempdir(), env=env, timeout=120)


class UseAppMaafwTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "maafw").mkdir()
        self.site = self.root / "site-packages"
        (self.site / "maa").mkdir(parents=True)
        self.spec = SimpleNamespace(origin=str(self.site / "maa" / "__init__.py"))

    def run_with(self, spec, environ: dict) -> bool:
        with mock.patch("importlib.util.find_spec", return_value=spec):
            return use_app_maafw(self.root, environ)

    def test_release_layout_points_maa_at_the_app_dlls(self) -> None:
        environ: dict = {}
        self.assertTrue(self.run_with(self.spec, environ))
        self.assertEqual(environ["MAAFW_BINARY_PATH"], str(self.root / "maafw"))

    def test_wheel_with_its_own_bin_is_left_alone(self) -> None:
        (self.site / "maa" / "bin").mkdir()
        environ: dict = {}
        self.assertFalse(self.run_with(self.spec, environ))
        self.assertNotIn("MAAFW_BINARY_PATH", environ)

    def test_existing_setting_wins(self) -> None:
        environ = {"MAAFW_BINARY_PATH": "C:/elsewhere"}
        self.assertFalse(self.run_with(self.spec, environ))
        self.assertEqual(environ["MAAFW_BINARY_PATH"], "C:/elsewhere")

    def test_no_maafw_folder_changes_nothing(self) -> None:
        (self.root / "maafw").rmdir()
        environ: dict = {}
        self.assertFalse(self.run_with(self.spec, environ))
        self.assertEqual(environ, {})

    def test_maa_not_installed_still_uses_the_app_dlls(self) -> None:
        environ: dict = {}
        self.assertTrue(self.run_with(None, environ))
        self.assertEqual(environ["MAAFW_BINARY_PATH"], str(self.root / "maafw"))


class LauncherTests(unittest.TestCase):
    def test_check_reports_every_package(self) -> None:
        result = launch("check")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["missing"], [])
        self.assertTrue(report["maa"].startswith("v5."))
        for name in ("numpy", "cv2", "scipy", "strenum", "mcp", "uvicorn"):
            self.assertIn(name, report)

    def test_check_exit_code_says_runtime_is_missing(self) -> None:
        # -I -S hides site-packages, like an embedded Python whose ._pth omits Lib/site-packages.
        result = launch("check", python_flags=("-I", "-S"))
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        missing = " ".join(json.loads(result.stdout)["missing"])
        self.assertIn("maa", missing)
        self.assertIn("mcp", missing)

    def test_serve_runs_the_server_module(self) -> None:
        result = launch("serve", "--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), __version__)

    def test_pip_command_runs_pip(self) -> None:
        result = launch("pip", "--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("pip "))

    def test_unknown_command_prints_usage(self) -> None:
        result = launch("bogus")
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)

    def test_bytecode_goes_to_the_tool_folder(self) -> None:
        code = "import sys; sys.path.insert(0, sys.argv[1]); import embedded; print(sys.pycache_prefix)"
        default = subprocess.run([sys.executable, "-c", code, str(TOOL_DIR)], capture_output=True, text=True,
                                 timeout=60, check=True)
        self.assertEqual(default.stdout.strip(), str(TOOL_DIR / ".pycache"))
        chosen = subprocess.run([sys.executable, "-X", "pycache_prefix=" + tempfile.gettempdir(), "-c", code,
                                 str(TOOL_DIR)], capture_output=True, text=True, timeout=60, check=True)
        self.assertEqual(chosen.stdout.strip(), tempfile.gettempdir())


class RequirementsSplitTests(unittest.TestCase):
    def test_full_requirements_include_the_server_ones(self) -> None:
        full = (TOOL_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
        server = (TOOL_DIR / "requirements-server.txt").read_text(encoding="utf-8")
        self.assertIn("-r requirements-server.txt", [line.strip() for line in full])
        self.assertIn("mcp", server)
        self.assertIn("uvicorn", server)
        self.assertNotIn("maafw", server)


if __name__ == "__main__":
    unittest.main()
