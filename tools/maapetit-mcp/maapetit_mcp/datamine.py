"""NPC and quest lookups joined from the CozyGameData datamine (read-only).

Quest text in ``BinOutput/Json/Task`` is Simplified Chinese. English comes from
TextMapCHS -> key -> TextMapEN, the same join the neighbor table uses.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import threading

_NORMALIZE_RE = re.compile(r"[^0-9a-z\u3040-\u30ff\u4e00-\u9fff]+")


def normalize(text: str) -> str:
    return _NORMALIZE_RE.sub(" ", (text or "").lower()).strip()


def similarity(query: str, candidate: str) -> float:
    q, c = normalize(query), normalize(candidate)
    if not q or not c:
        return 0.0
    if q == c:
        return 1.0
    shorter, longer = (q, c) if len(q) <= len(c) else (c, q)
    if len(shorter) >= 5 and shorter in longer:
        return 0.9 + 0.08 * len(shorter) / len(longer)
    matcher = SequenceMatcher(None, q, c, autojunk=False)
    if matcher.real_quick_ratio() < 0.4 or matcher.quick_ratio() < 0.4:
        return 0.0
    return matcher.ratio()


def _read(path: Path):
    with open(path, "rb") as handle:
        return json.loads(handle.read().decode("utf-8-sig"))


def _l10n(obj, key: str) -> str:
    value = (obj or {}).get(key)
    if isinstance(value, dict):
        return str(value.get("value") or "")
    return ""


NEEDED_FILES = (
    "TextMap/TextMapEN.json",
    "TextMap/TextMapCHS.json",
    "BinOutput/Json/Task/",
    "ExcelBinOutput/BThemeSeasonStoryTaskCfg.json",
    "ExcelBinOutput/BStoryCfg.json",
)


class Datamine:
    def __init__(self, data_dir: Path, neighbor_table: Path, searched: list[Path] | None = None) -> None:
        self.data_dir = data_dir
        self.searched = list(searched or [data_dir])
        self.neighbor_table = neighbor_table
        self._lock = threading.Lock()
        self._en: dict[str, str] | None = None
        self._chs_keys: dict[str, list[str]] | None = None
        self._index: dict | None = None
        self._enrich_cache: dict[str, dict | None] = {}

    @property
    def available(self) -> bool:
        return (self.data_dir / "TextMap" / "TextMapEN.json").is_file()

    def info(self) -> dict:
        version = {}
        try:
            version = _read(self.data_dir / "version.json")
        except (OSError, ValueError):
            pass
        info = {
            "data_dir": str(self.data_dir),
            "available": self.available,
            "build": version.get("build"),
            "dataRevision": version.get("dataRevision"),
            "neighbor_table": str(self.neighbor_table),
            "neighbor_table_present": self.neighbor_table.is_file(),
        }
        if not self.available:
            info["searched"] = [str(path) for path in self.searched]
            info["hint"] = (
                "Optional. Without it, lookup_quest and the quest match in read_quest_tracker/get_state are off; "
                "lookup_npc and Auto Quest use the shipped neighbor table. To enable, copy the repository's "
                "data\\CozyGameData folder (at least " + ", ".join(NEEDED_FILES) + ") to the first searched "
                "folder, set MAAPETIT_DATAMINE, or pass --data."
            )
        return info

    # Text -------------------------------------------------------------------

    def _textmaps(self) -> tuple[dict[str, str], dict[str, list[str]]]:
        if self._en is None or self._chs_keys is None:
            en = _read(self.data_dir / "TextMap" / "TextMapEN.json")
            chs = _read(self.data_dir / "TextMap" / "TextMapCHS.json")
            reverse: dict[str, list[str]] = {}
            for key, value in chs.items():
                if isinstance(value, str):
                    reverse.setdefault(value, []).append(key)
            self._en, self._chs_keys = en, reverse
        return self._en, self._chs_keys

    def en(self, chs_text: str) -> str:
        if not chs_text:
            return ""
        en, reverse = self._textmaps()
        for key in reverse.get(chs_text, ()):
            text = en.get(key)
            if text:
                return text
        return ""

    def text(self, key) -> str:
        en, _ = self._textmaps()
        return en.get(str(key), "") if key not in (None, "", 0) else ""

    # NPCs -------------------------------------------------------------------

    def neighbors(self) -> list[dict]:
        try:
            table = _read(self.neighbor_table)
        except (OSError, ValueError):
            return []
        return [row for row in table.get("neighbors", []) if isinstance(row, dict)]

    def lookup_npc(self, name: str, limit: int = 5) -> dict:
        query = (name or "").strip()
        rows = self.neighbors()
        if not rows:
            return {"query": query, "matches": [], "error": f"No neighbor table at {self.neighbor_table}."}
        scored = []
        for row in rows:
            if query.isdigit() and int(query) == row.get("id"):
                scored.append((1.0, "id", row))
                continue
            best, field = 0.0, ""
            for key in ("en", "zh_cn", "zh_tw", "ja"):
                score = similarity(query, row.get(key) or "")
                if score > best:
                    best, field = score, key
            if best >= 0.5:
                scored.append((best, field, row))
        scored.sort(key=lambda item: (-item[0], item[2].get("id", 0)))
        return {
            "query": query,
            "matches": [{**row, "score": round(score, 3), "matched": field} for score, field, row in scored[:max(1, limit)]],
            "navigable_rule": "identity 1 (story neighbor) or 2 (resident) and id < 60000; shopkeepers and pets are not on the map's neighbor list",
        }

    # Quests -----------------------------------------------------------------

    def _quest_index(self) -> dict:
        with self._lock:
            if self._index is not None:
                return self._index
            base = self.data_dir / "BinOutput" / "Json" / "Task"
            tasks: dict[int, dict] = {}
            steps: dict[int, dict] = {}
            chapters: dict[int, dict] = {}
            for path in (base / "Step").glob("*.json"):
                raw = _read(path)
                objectives = [
                    _l10n(item, "conditionDes_l10n")
                    for item in ((raw.get("finishConditionTrackingTree") or {}).get("lstTrackingDes") or [])
                ]
                steps[int(raw.get("id", path.stem))] = {
                    "name": self.en(_l10n(raw, "name_l10n")),
                    "desc": self.en(_l10n(raw, "desc_l10n")),
                    "objectives": [self.en(text) or text for text in objectives if text],
                    "icon": Path(str(raw.get("iconpath") or "")).stem,
                }
            for path in (base / "Task").glob("*.json"):
                raw = _read(path)
                name_chs = _l10n(raw, "name_l10n")
                tasks[int(raw.get("id", path.stem))] = {
                    "name": self.en(name_chs) or name_chs,
                    "name_chs": name_chs,
                    "desc": self.en(_l10n(raw, "desc_l10n")),
                    "steps": [int(item) for item in raw.get("alltaskstepids") or []],
                    "next": [int(item) for item in raw.get("nexttaskids") or []],
                }
            for path in (base / "Chapter").glob("*.json"):
                raw = _read(path)
                name_chs = _l10n(raw, "name_l10n")
                chapters[int(raw.get("id", path.stem))] = {
                    "name": self.en(name_chs) or name_chs,
                    "type": raw.get("chaptertype"),
                    "tasks": [int(item) for item in raw.get("alltaskid") or []],
                    "start": raw.get("starttaskid"),
                    "end": raw.get("endtaskids") or [],
                }
            chapter_of = {task: chapter for chapter, row in chapters.items() for task in row["tasks"]}
            season_of: dict[int, dict] = {}
            for row in self._excel("BThemeSeasonStoryTaskCfg"):
                ids = [int(item) for item in re.findall(r"\d+", str(row.get("taskgrouplist", "")))]
                entry = {"id": row.get("id"), "title": self.text(row.get("textid_tasktitle")), "tasks": len(ids)}
                for order, task_id in enumerate(ids, 1):
                    season_of[task_id] = {**entry, "order": order}
            stories = [
                {"id": row.get("id"), "npc_id": row.get("npcid"), "order": row.get("storyorder"),
                 "title": self.text(row.get("textid_storytitle"))}
                for row in self._excel("BStoryCfg")
            ]
            self._index = {"tasks": tasks, "steps": steps, "chapters": chapters, "chapter_of": chapter_of,
                           "season_of": season_of, "stories": stories}
            return self._index

    def _excel(self, name: str) -> list[dict]:
        try:
            data = _read(self.data_dir / "ExcelBinOutput" / f"{name}.json")
        except (OSError, ValueError):
            return []
        return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []

    def lookup_quest(self, text: str, limit: int = 3) -> dict:
        query = (text or "").strip()
        if not self.available:
            return {"query": query, "matches": [], "error": f"Datamine not found (looked in {', '.join(str(path) for path in self.searched)}); "
                    "see game_status.datamine.hint."}
        index = self._quest_index()
        scored: list[tuple[float, int, int | None, str]] = []
        for task_id, task in index["tasks"].items():
            best = (similarity(query, task["name"]), None, "task title")
            for step_id in task["steps"]:
                step = index["steps"].get(step_id) or {}
                for label, value in [("step objective", item) for item in step.get("objectives", [])] + [("step name", step.get("name", ""))]:
                    score = similarity(query, value)
                    if score > best[0]:
                        best = (score, step_id, label)
            if best[0] >= 0.55:
                scored.append((best[0], task_id, best[1], best[2]))
        scored.sort(key=lambda item: -item[0])
        return {"query": query, "matches": [self._describe(task_id, step_id, score, how)
                                            for score, task_id, step_id, how in scored[:max(1, limit)]]}

    def _describe(self, task_id: int, step_id: int | None, score: float, how: str) -> dict:
        index = self._quest_index()
        task = index["tasks"][task_id]
        steps = task["steps"]
        position = steps.index(step_id) + 1 if step_id in steps else None
        chapter_id = index["chapter_of"].get(task_id)
        chapter = index["chapters"].get(chapter_id) if chapter_id is not None else None
        def step_view(sid: int) -> dict:
            step = index["steps"].get(sid) or {}
            return {"id": sid, "name": step.get("name"), "objectives": step.get("objectives", []), "icon": step.get("icon")}
        remaining = steps[position:] if position else []
        result = {
            "score": round(score, 3),
            "matched": how,
            "task": {"id": task_id, "name": task["name"], "desc": task["desc"]},
            "step": {**step_view(step_id), "order": position, "of": len(steps)} if step_id is not None else None,
            "next_steps": [step_view(sid) for sid in remaining[:5]],
            "next_tasks": [{"id": nid, "name": index["tasks"].get(nid, {}).get("name")} for nid in task["next"]],
            "chapter": {"id": chapter_id, "name": chapter["name"], "type": chapter["type"],
                        "task_order": chapter["tasks"].index(task_id) + 1, "tasks": len(chapter["tasks"])} if chapter else None,
            "season_story": index["season_of"].get(task_id),
        }
        story = next((row for row in index["stories"] if row["title"] and normalize(row["title"]) == normalize(task["name"])), None)
        if story is not None:
            result["npc_story"] = story
        return result

    def enrich(self, objective: str, title: str = "") -> dict | None:
        """Best quest match for the tracker, cached per text, for snapshots."""
        key = f"{title}\n{objective}"
        if key in self._enrich_cache:
            return self._enrich_cache[key]
        best = None
        if self.available and (objective or title):
            for text in (objective, title):
                if not text:
                    continue
                matches = self.lookup_quest(text, limit=1)["matches"]
                if matches and (best is None or matches[0]["score"] > best["score"]):
                    best = matches[0]
        if best is not None:
            best = {
                "score": best["score"],
                "task": best["task"]["name"],
                "task_id": best["task"]["id"],
                "step_order": (best.get("step") or {}).get("order"),
                "steps": (best.get("step") or {}).get("of"),
                "chapter": (best.get("chapter") or {}).get("name"),
                "next": [step["objectives"][0] if step["objectives"] else step["name"] for step in best["next_steps"][:2]],
                "next_tasks": [item["name"] for item in best["next_tasks"]],
            }
        if len(self._enrich_cache) > 256:
            self._enrich_cache.clear()
        self._enrich_cache[key] = best
        return best
