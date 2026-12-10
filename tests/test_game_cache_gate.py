"""The game's LocalLow cache is read only when the user opts in, and never written."""
from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from action import island_map  # noqa: E402

GAME_CACHE_MODULES = (
    ROOT / "agent" / "navigation" / "game_cache.py",
    ROOT / "agent" / "navigation" / "game_cache_map.py",
    ROOT / "tools" / "game_cache_probe.py",
)
WRITE_CALLS = {
    "write_bytes", "write_text", "write_json", "mkdir", "unlink", "rename", "replace", "rmtree",
    "touch", "chmod", "imwrite", "savez", "save", "remove", "makedirs", "copy", "copyfile", "move",
}


class _Runtime(SimpleNamespace):
    def __init__(self) -> None:
        super().__init__(lines=[])

    def log(self, text: str, **_kw) -> None:
        self.lines.append(text)


class GameCacheGateTests(unittest.TestCase):
    def test_disabled_gate_never_touches_game_cache(self):
        rt = _Runtime()
        meta: dict = {}
        with patch.object(island_map, "_inject_game_cache_meta") as inject, \
                patch.object(island_map, "attach_terrain_from_meta") as attach, \
                patch("navigation.game_cache_map.select_cache_set") as select:
            self.assertFalse(island_map._attach_optional_game_cache(rt, object(), meta, None, False))
        inject.assert_not_called()
        attach.assert_not_called()
        select.assert_not_called()
        self.assertEqual(meta, {})
        self.assertTrue(rt.lines)

    def test_enabled_gate_reads_cache(self):
        rt = _Runtime()
        with patch.object(island_map, "_inject_game_cache_meta", return_value=True) as inject, \
                patch.object(island_map, "attach_terrain_from_meta", return_value=True) as attach:
            self.assertTrue(island_map._attach_optional_game_cache(rt, "grid", {}, "root", True))
        inject.assert_called_once()
        attach.assert_called_once()

    def test_pipeline_and_option_default_off(self):
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "gathering.json").read_text(encoding="utf-8"))
        for node in ("MaaPetit_IslandMapInit", "MaaPetit_IslandMapUpdate"):
            self.assertIs(pipeline[node]["custom_action_param"]["use_game_cache"], False)
        options = json.loads((ROOT / "options" / "Gathering.json").read_text(encoding="utf-8"))["option"]
        self.assertEqual(options["IslandMap_UseGameCache"]["default_case"], "No")
        self.assertEqual(options["MapSource"]["default_case"], "pano")

    def test_game_cache_modules_are_read_only(self):
        for path in GAME_CACHE_MODULES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                self.assertNotIn(name, WRITE_CALLS, f"{path.name}:{node.lineno} calls {name}")
                if name == "open":
                    mode = node.args[1] if len(node.args) > 1 else next(
                        (kw.value for kw in node.keywords if kw.arg == "mode"), None)
                    text = mode.value if isinstance(mode, ast.Constant) else "r"
                    self.assertFalse(set(str(text)) & set("wax+"), f"{path.name}:{node.lineno} opens for writing")


if __name__ == "__main__":
    unittest.main()
