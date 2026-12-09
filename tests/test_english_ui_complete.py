"""English UI coverage for interface strings and agent logs.

Fails when a Simplified Chinese interface string has no English text, or when
an agent log/notify/stop message is Chinese and ``agent_log_en.json`` cannot
translate it.
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "agent"
if str(AGENT) not in sys.path:
    sys.path.insert(0, str(AGENT))

import log_i18n  # noqa: E402

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
PLACEHOLDER_RE = re.compile(r"\{(\d+)\}")
LOG_CALLS = {"log", "notify", "write_message", "localize_log", "TaskStopped"}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _joined_template(node: ast.AST) -> str | None:
    if not isinstance(node, ast.JoinedStr):
        return None
    parts: list[str] = []
    number = 0
    has_cjk = False
    for value in node.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            if CJK_RE.search(value.value):
                has_cjk = True
            parts.append(value.value)
        elif isinstance(value, ast.FormattedValue):
            parts.append(f"{{{number}}}")
            number += 1
        else:
            return None
    if not has_cjk:
        return None
    return "".join(parts)


def _message_templates(node: ast.AST | None) -> list[str]:
    """Chinese text that a log call would display from this expression."""
    if node is None:
        return []
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and CJK_RE.search(node.value):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        template = _joined_template(node)
        return [template] if template else []
    if isinstance(node, ast.IfExp):
        return _message_templates(node.body) + _message_templates(node.orelse)
    if isinstance(node, ast.BinOp):
        return _message_templates(node.left) + _message_templates(node.right)
    if isinstance(node, ast.Call) and _call_name(node.func) == "localize_log" and node.args:
        return _message_templates(node.args[0])
    return []


def _assigned_templates(function: ast.AST, name: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(function):
        targets: list[ast.AST] = []
        value = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                found.extend(_message_templates(value))
    return found


def _log_templates() -> list[tuple[str, int, str]]:
    """Every Chinese template passed to a user-visible agent log call."""
    found: list[tuple[str, int, str]] = []
    for path in sorted(AGENT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        functions = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node.func)
            if name not in LOG_CALLS or not node.args:
                continue
            arg = node.args[0]
            templates = _message_templates(arg)
            if isinstance(arg, ast.Name):
                owner = parents.get(node)
                while owner is not None and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    owner = parents.get(owner)
                if owner is not None:
                    templates.extend(_assigned_templates(owner, arg.id))
            if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name):
                helper = functions.get(arg.func.id)
                if helper is not None:
                    for statement in ast.walk(helper):
                        if isinstance(statement, ast.Return):
                            templates.extend(_message_templates(statement.value))
            relative = path.relative_to(ROOT).as_posix()
            for template in templates:
                found.append((relative, node.lineno, template))
    return found


class EnglishUiCompleteTests(unittest.TestCase):
    def test_zh_cn_keys_have_english_text(self):
        interface = _read_json(ROOT / "interface.json")
        languages = interface["languages"]
        zh = _read_json(ROOT / languages["zh_cn"])
        en = _read_json(ROOT / languages["en_us"])
        missing = sorted(key for key in zh if key not in en or not str(en.get(key, "")).strip())
        self.assertEqual(missing, [], f"zh_cn keys with no en_us text: {missing}")
        cjk = {key: value for key, value in en.items() if CJK_RE.search(str(value))}
        self.assertEqual(cjk, {}, f"en_us.json still contains Chinese: {cjk}")

    def test_interface_chinese_is_only_the_window_title(self):
        """OCR and window matching may keep 星布谷地. Labels must be $keys."""
        interface = _read_json(ROOT / "interface.json")
        chinese: list[str] = []

        def walk(node, path: str) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    walk(value, f"{path}.{key}")
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    walk(value, f"{path}[{index}]")
            elif isinstance(node, str) and CJK_RE.search(node):
                chinese.append(f"{path}={node}")

        walk(interface, "interface.json")
        self.assertEqual(
            chinese,
            ['interface.json.controller[0].win32.window_regex=^\\s*(Petit\\s*Planet|星布谷地)\\s*$'],
        )
        for imported in interface.get("import", []):
            walk(_read_json(ROOT / imported), imported)
        leftover = [item for item in chinese if not item.startswith("interface.json.controller")]
        self.assertEqual(leftover, [], f"Imported task/option files still contain Chinese: {leftover}")

    def test_agent_log_calls_have_english_mappings(self):
        catalog = _read_json(ROOT / "resource" / "i18n" / "agent_log_en.json")
        missing = [
            f"{path}:{line}: {template}"
            for path, line, template in _log_templates()
            if template not in catalog or not str(catalog[template]).strip()
        ]
        self.assertEqual(missing, [], "Chinese agent log text without an English mapping:\n" + "\n".join(missing))
        broken = []
        for zh, en in catalog.items():
            if not isinstance(en, str) or not en.strip() or CJK_RE.search(en):
                broken.append(zh)
                continue
            if set(PLACEHOLDER_RE.findall(zh)) != set(PLACEHOLDER_RE.findall(en)):
                broken.append(zh)
        self.assertEqual(broken, [], f"agent_log_en.json entries are not usable English: {broken[:12]}")

    def test_catalog_round_trip_keeps_placeholders(self):
        catalog = _read_json(ROOT / "resource" / "i18n" / "agent_log_en.json")
        previous = os.environ.get("PI_CLIENT_LANGUAGE")
        os.environ["PI_CLIENT_LANGUAGE"] = "en_us"
        log_i18n.reload()
        try:
            failed = []
            for zh in catalog:
                numbers = sorted({int(number) for number in PLACEHOLDER_RE.findall(zh)})
                sample = zh
                values = {}
                for number in numbers:
                    token = f"VAL{number}X"
                    values[number] = token
                    sample = sample.replace("{" + str(number) + "}", token)
                translated = log_i18n.localize_log(sample)
                if CJK_RE.search(translated) or any(token not in translated for token in values.values()):
                    failed.append(zh)
            self.assertEqual(failed, [], f"Catalog entries that do not translate cleanly: {failed[:12]}")
            self.assertEqual(log_i18n.localize_log("任务已停止。"), "Task stopped.")
        finally:
            if previous is None:
                os.environ.pop("PI_CLIENT_LANGUAGE", None)
            else:
                os.environ["PI_CLIENT_LANGUAGE"] = previous
            log_i18n.reload()


if __name__ == "__main__":
    unittest.main()
