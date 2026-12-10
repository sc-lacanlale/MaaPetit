"""MaaPetit tasks from interface.json, option overrides as MXU builds them, and a task runner."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from maa.agent_client import AgentClient
from maa.resource import Resource
from maa.tasker import Tasker
from game_keys import NODE_ALIASES, node_name

AUTO_SPRINT_NODE = "MaaPetit_Assist_AutoSprint"


@dataclass(frozen=True)
class TaskDef:
    name: str
    entry: str
    label: str
    description: str
    groups: tuple[str, ...]
    options: tuple[str, ...]
    pipeline_override: dict = field(default_factory=dict, compare=False)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "entry": self.entry,
            "label": self.label,
            "description": self.description,
            "groups": list(self.groups),
            "options": list(self.options),
        }


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def deep_merge(base: dict, extra: dict) -> dict:
    result = deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


class InterfaceCatalog:
    """interface.json plus its ``import`` files, with English labels when available."""

    def __init__(self, root: Path, language: str = "en_us") -> None:
        self.root = root
        self.interface = _read_json(root / "interface.json")
        self.options: dict[str, dict] = dict(self.interface.get("option") or {})
        self.global_options: list[str] = list(self.interface.get("global_option") or [])
        tasks = list(self.interface.get("task") or [])
        for relative in self.interface.get("import") or []:
            path = root / relative
            if not path.is_file():
                continue
            data = _read_json(path)
            self.options.update(data.get("option") or {})
            self.global_options.extend(data.get("global_option") or [])
            tasks.extend(data.get("task") or [])
        self.translations = self._translations(language)
        self.tasks: dict[str, TaskDef] = {}
        for item in tasks:
            if not item.get("name") or not item.get("entry"):
                continue
            self.tasks[item["name"]] = TaskDef(
                name=item["name"],
                entry=item["entry"],
                label=self.text(item.get("label", item["name"])),
                description=self.text(item.get("description", "")),
                groups=tuple(item.get("group") or ()),
                options=tuple(item.get("option") or ()),
                pipeline_override=item.get("pipeline_override") or {},
            )

    def _translations(self, language: str) -> dict[str, str]:
        relative = (self.interface.get("languages") or {}).get(language)
        if not relative:
            return {}
        path = self.root / relative
        try:
            data = _read_json(path)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def text(self, value: str) -> str:
        if isinstance(value, str) and value.startswith("$"):
            return str(self.translations.get(value[1:], value))
        return value or ""

    def resolve(self, name: str) -> tuple[TaskDef | None, str]:
        """A task name, a task label, or a raw pipeline entry."""
        if name in self.tasks:
            task = self.tasks[name]
            return task, task.entry
        lowered = name.strip().lower()
        for task in self.tasks.values():
            if task.label.lower() == lowered or task.entry.lower() == lowered:
                return task, task.entry
        return None, name

    def option_summary(self, key: str) -> dict:
        option = self.options.get(key) or {}
        summary = {"name": key, "type": option.get("type", "select"), "label": self.text(option.get("label", key))}
        if "cases" in option:
            summary["cases"] = [case.get("name") for case in option["cases"]]
            summary["default"] = option.get("default_case")
        if "inputs" in option:
            summary["inputs"] = {item["name"]: item.get("default", "") for item in option["inputs"]}
        return summary

    # Saved MXU settings ---------------------------------------------------

    def saved_config(self) -> dict:
        path = self.root / "config" / "mxu-MaaPetit.json"
        try:
            data = _read_json(path)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def saved_task_values(self, task_name: str) -> dict:
        config = self.saved_config()
        instances = config.get("instances") or []
        active = next((item for item in instances if item.get("id") == config.get("lastActiveInstanceId")), None)
        for instance in ([active] if active else []) + list(instances):
            for task in (instance or {}).get("tasks") or []:
                if task.get("taskName") == task_name and isinstance(task.get("optionValues"), dict):
                    return task["optionValues"]
        return {}

    def saved_global_values(self) -> dict:
        values = self.saved_config().get("globalOptionValues")
        return values if isinstance(values, dict) else {}

    def saved_auto_sprint(self) -> bool:
        """The resident Auto-Sprint switch, which MXU also sends with every task."""
        settings = self.saved_config().get("settings")
        exploration = settings.get("exploration") if isinstance(settings, dict) else None
        return isinstance(exploration, dict) and exploration.get("AssistAutoSprint") is True

    def saved_key_values(self) -> dict:
        """GameKey_* values from every saved task (active instance first), then the global settings."""
        config = self.saved_config()
        instances = config.get("instances") or []
        active = next((item for item in instances if item.get("id") == config.get("lastActiveInstanceId")), None)
        found: dict = {}
        for instance in ([active] if active else []) + list(instances):
            for task in (instance or {}).get("tasks") or []:
                for key, value in (task.get("optionValues") or {}).items():
                    if key.startswith("GameKey_"):
                        found.setdefault(key, value)
        found.update({key: value for key, value in self.saved_global_values().items() if key.startswith("GameKey_")})
        return found

    # Overrides ------------------------------------------------------------

    def _option_overrides(self, key: str, values: dict, out: list[dict]) -> None:
        option = self.options.get(key)
        if option is None:
            return
        kind = option.get("type", "select")
        value = normalize_value(kind, values.get(key))
        cases = option.get("cases") or []
        if kind == "checkbox":
            chosen = set(value["caseNames"] if value else option.get("default_case") or [])
            for case in cases:
                if case.get("name") in chosen and case.get("pipeline_override"):
                    out.append(case["pipeline_override"])
            return
        if kind in ("select", "switch"):
            if value is None:
                case_name = option.get("default_case") or (cases[0].get("name") if cases else "")
            elif kind == "switch":
                case_name = _switch_case(cases, value["value"])
            else:
                case_name = value["caseName"]
            case = next((item for item in cases if item.get("name") == case_name), None)
            if case is None:
                return
            if case.get("pipeline_override"):
                out.append(case["pipeline_override"])
            for nested in case.get("option") or []:
                self._option_overrides(nested, values, out)
            return
        if kind == "input" and option.get("pipeline_override"):
            given = (value or {}).get("values", {})
            out.append(fill_inputs(option["pipeline_override"], option.get("inputs") or [], given))

    def build_override(self, task: TaskDef | None, values: dict | None = None, global_values: dict | None = None) -> dict:
        """resident Auto-Sprint < global options < task options; ``custom_action_param`` objects merge as MXU merges them."""
        overrides: list[dict] = [
            {AUTO_SPRINT_NODE: {"custom_action_param": {"value": self.saved_auto_sprint()}}},
        ]
        if task is not None and task.pipeline_override:
            overrides.append(task.pipeline_override)
        merged_global = {**self.saved_global_values(), **(global_values or {})}
        for key in self.global_options:
            self._option_overrides(key, merged_global, overrides)
        if task is not None:
            merged_task = {**self.saved_task_values(task.name), **(values or {})}
            for key in task.options:
                self._option_overrides(key, merged_task, overrides)
        result: dict = {}
        for override in overrides:
            result = deep_merge(result, override)
        return result

    def game_key_values(self) -> dict[str, str]:
        """``{"map": "m", ...}`` from the saved GameKey_* settings (falls back to defaults)."""
        reverse = {node: action for action, node in NODE_ALIASES.items()}
        values = self.saved_key_values()
        overrides: list[dict] = []
        for key in self.options:
            if key.startswith("GameKey_"):
                self._option_overrides(key, values, overrides)
        keys: dict[str, str] = {}
        for override in overrides:
            keys.update(self._key_actions(override, reverse))
        return keys

    @staticmethod
    def _key_actions(override: dict, reverse: dict[str, str]) -> dict[str, str]:
        keys: dict[str, str] = {}
        for node, body in override.items():
            if not node.startswith("MaaPetit_Key_") or not isinstance(body, dict):
                continue
            params = body.get("custom_action_param") or {}
            key = params.get("key") if isinstance(params, dict) else None
            if not isinstance(key, str):
                continue
            action = reverse.get(node)
            if action is None:
                action = re.sub(r"(?<!^)(?=[A-Z])", "_", node[len("MaaPetit_Key_"):]).lower()
                if node_name(action) != node:
                    continue
            keys[action] = key
        return keys


def normalize_value(kind: str, value) -> dict | None:
    """Accept MXU's saved shapes or plain values (``"m"``, ``True``, ``["a"]``, ``{"path": "..."}``)."""
    if value is None:
        return None
    if isinstance(value, dict) and value.get("type") in ("select", "checkbox", "switch", "input", "hotkey"):
        return value
    if kind == "select":
        return {"type": "select", "caseName": str(value)}
    if kind == "switch":
        if isinstance(value, str):
            value = value.strip().lower() in ("yes", "true", "1", "on")
        return {"type": "switch", "value": bool(value)}
    if kind == "checkbox":
        names = value if isinstance(value, (list, tuple)) else [value]
        return {"type": "checkbox", "caseNames": [str(item) for item in names]}
    if kind == "input":
        return {"type": "input", "values": {k: str(v) for k, v in (value.items() if isinstance(value, dict) else [])}}
    return None


def _switch_case(cases: list[dict], checked: bool) -> str:
    wanted = ("yes", "true", "on", "1") if checked else ("no", "false", "off", "0")
    for case in cases:
        if str(case.get("name", "")).lower() in wanted:
            return case["name"]
    return "Yes" if checked else "No"


def fill_inputs(template: dict, inputs: list[dict], given: dict) -> dict:
    text = json.dumps(template, ensure_ascii=False)
    for item in inputs:
        name = item["name"]
        raw = str(given.get(name, item.get("default", "")) or "")
        placeholder = "{" + name + "}"
        kind = item.get("pipeline_type", "string")
        if kind == "int":
            literal = str(int(raw)) if re.fullmatch(r"-?\d+", raw.strip()) else "0"
        elif kind == "bool":
            literal = "true" if raw.lower() in ("true", "1", "yes", "y") else "false"
        else:
            literal = json.dumps(raw, ensure_ascii=False)
        text = text.replace(f'"{placeholder}"', literal)
        text = text.replace(placeholder, literal.strip('"') if kind == "string" else literal)
    return json.loads(text)


class TaskRunner:
    """Runs a MaaPetit entry through the resource bundle and the Python agent, like MXU does.

    The agent child is started from interface.json ``agent`` (``./python/python.exe
    -u ./agent/main.py <id>``) with the same ``PI_*`` environment MXU passes.
    """

    def __init__(self, root: Path, catalog: InterfaceCatalog, backends, *, controller_name: str = "petit_windows",
                 language: str = "en_us", log_dir: Path | None = None) -> None:
        self.root = root
        self.catalog = catalog
        self.backends = backends
        self.controller_name = controller_name
        self.language = language
        self.log_dir = log_dir or (root / "debug" / "mcp")
        self._lock = threading.RLock()
        self._resource: Resource | None = None
        self._agent: AgentClient | None = None
        self._child: subprocess.Popen | None = None
        self._tasker: Tasker | None = None
        self._bound_controller = None
        self._job = None
        self._current: dict | None = None
        self._history: list[dict] = []
        self._agent_log: str | None = None

    def agent_command(self, identifier: str) -> list[str]:
        spec = self.catalog.interface.get("agent") or {}
        exe = str(spec.get("child_exec") or "python")
        candidate = (self.root / exe).resolve() if exe.startswith(".") else Path(exe)
        python = str(candidate) if candidate.is_file() else sys.executable
        args = [str((self.root / arg).resolve()) if arg.startswith("./") else arg for arg in spec.get("child_args") or []]
        return [python, *args, identifier]

    def agent_env(self) -> dict[str, str]:
        env = dict(os.environ)
        interface = self.catalog.interface
        controller = next((c for c in interface.get("controller", []) if c.get("name") == self.controller_name), None)
        resource = next(iter(interface.get("resource") or []), None)
        env.update({
            "PI_INTERFACE_VERSION": "v2.10.1",
            "PI_CLIENT_NAME": "MaaPetit-MCP",
            "PI_CLIENT_LANGUAGE": self.language,
            "PYTHONIOENCODING": "utf-8",
        })
        if interface.get("version"):
            env["PI_VERSION"] = str(interface["version"])
        if controller is not None:
            env["PI_CONTROLLER"] = json.dumps(_resolve_labels(controller, self.catalog), ensure_ascii=False)
        if resource is not None:
            env["PI_RESOURCE"] = json.dumps(_resolve_labels(resource, self.catalog), ensure_ascii=False)
        return env

    def _ensure(self) -> Tasker:
        backend = self.backends.get()
        controller = backend.maa_controller()
        if controller is None:
            raise RuntimeError("run_task needs the live Win32 backend; the replay backend cannot run tasks.")
        if self._child is not None and self._child.poll() is not None:
            self._shutdown_agent()
        if self._resource is None:
            resource = Resource()
            agent = AgentClient()
            agent.bind(resource)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"agent-{datetime.now():%Y%m%d-%H%M%S}.log"
            log = open(log_path, "ab")
            self._child = subprocess.Popen(
                self.agent_command(agent.identifier), cwd=str(self.root), env=self.agent_env(),
                stdout=log, stderr=subprocess.STDOUT,
            )
            log.close()
            if not agent.connect():
                self._child.kill()
                self._child = None
                raise RuntimeError(f"The MaaPetit agent did not connect; see {log_path}.")
            first = (self.catalog.interface.get("resource") or [{}])[0]
            for relative in first.get("path") or ["./resource"]:
                path = str((self.root / relative).resolve())
                if not resource.post_bundle(path).wait().succeeded:
                    raise RuntimeError(f"Could not load the resource bundle {path}.")
            self._resource, self._agent = resource, agent
            self._agent_log = str(log_path)
        if self._tasker is None or self._bound_controller is not controller:
            tasker = Tasker()
            if not tasker.bind(self._resource, controller):
                raise RuntimeError("Could not bind the task runner to the game controller.")
            self._tasker, self._bound_controller = tasker, controller
        return self._tasker

    def run(self, name: str, options: dict | None = None, global_options: dict | None = None,
            override: dict | None = None, wait_s: float = 0.0) -> dict:
        with self._lock:
            if self._job is not None and not self._job.done:
                raise RuntimeError(f"A task is already running ({self._current['entry']}); call stop_task first.")
            task, entry = self.catalog.resolve(name)
            pipeline = self.catalog.build_override(task, options, global_options)
            if override:
                pipeline = deep_merge(pipeline, override)
            tasker = self._ensure()
            self._job = tasker.post_task(entry, pipeline)
            self._current = {
                "task": task.name if task else None,
                "entry": entry,
                "started": time.time(),
                "override_nodes": sorted(pipeline),
                "agent_log": self._agent_log,
            }
        if wait_s > 0:
            deadline = time.monotonic() + min(wait_s, 600.0)
            while time.monotonic() < deadline and not self._job.done:
                time.sleep(0.2)
        return self.status()

    def stop(self) -> dict:
        with self._lock:
            if self._tasker is None or self._job is None or self._job.done:
                return {**self.status(), "stopped": False, "note": "no task running"}
            self._current["stop_requested"] = time.time()
            self._tasker.post_stop().wait()
        return {**self.status(), "stopped": True}

    def status(self) -> dict:
        job = self._job
        if job is None or self._current is None:
            return {"running": False, "current": None, "history": self._history[-5:]}
        state = "running"
        if job.done:
            # MaaFramework can report a stopped pipeline as succeeded; stop_task decides.
            if self._current.get("stop_requested"):
                state = "stopped"
            else:
                state = "succeeded" if job.succeeded else "failed"
            if not any(item.get("started") == self._current["started"] for item in self._history):
                self._history.append({**self._current, "result": state, "ended": time.time()})
        return {
            "running": not job.done,
            "state": state,
            "current": {**self._current, "elapsed_s": round(time.time() - self._current["started"], 1)},
            "agent_alive": self._child is not None and self._child.poll() is None,
            "history": self._history[-5:],
        }

    def _shutdown_agent(self) -> None:
        if self._agent is not None:
            try:
                self._agent.disconnect()
            except (RuntimeError, OSError):
                pass
        if self._child is not None and self._child.poll() is None:
            self._child.terminate()
            try:
                self._child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._child.kill()
        self._resource = self._agent = self._child = self._tasker = None
        self._bound_controller = None

    def close(self) -> None:
        with self._lock:
            if self._tasker is not None and self._job is not None and not self._job.done:
                self._tasker.post_stop().wait()
            self._shutdown_agent()


def _resolve_labels(obj: dict, catalog: InterfaceCatalog) -> dict:
    return {key: catalog.text(value) if isinstance(value, str) else value for key, value in obj.items()}
