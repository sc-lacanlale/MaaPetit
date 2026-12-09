"""Official neighbor names from BNpcCfg and the game TextMap.

Quest objectives are matched against English, Simplified Chinese, Traditional
Chinese, and Japanese. The form that appears in the objective is what map
navigation searches for, because that is the name the current client draws.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import re
from pathlib import Path


_DATA = Path(__file__).resolve().parents[2] / "data" / "CozyGameData"
_LATIN_RE = re.compile(r"[A-Za-z]")
_TEXTMAPS = {
    "en": "TextMapEN.json",
    "zh_cn": "TextMapCHS.json",
    "zh_tw": "TextMapCHT.json",
    "ja": "TextMapJP.json",
}


@dataclass(frozen=True)
class NpcMatch:
    """One neighbor named by the quest objective."""

    name: str
    en: str
    zh_cn: str
    zh_tw: str
    ja: str


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def neighbor_names() -> tuple[NpcMatch, ...]:
    """Every BNpcCfg neighbor that has a TextMap name. Empty when the data is absent."""
    table = _load_json(_DATA / "ExcelBinOutput" / "BNpcCfg.json")
    if not isinstance(table, list):
        return ()
    maps = {lang: _load_json(_DATA / "TextMap" / filename) or {} for lang, filename in _TEXTMAPS.items()}
    found: list[NpcMatch] = []
    for row in table:
        if not isinstance(row, dict) or not row.get("textid_name"):
            continue
        key = str(row["textid_name"])
        names = {lang: str(book.get(key) or "").strip() for lang, book in maps.items()}
        if not any(names.values()):
            continue
        found.append(NpcMatch(
            name=names["en"] or names["zh_cn"] or names["zh_tw"] or names["ja"],
            en=names["en"],
            zh_cn=names["zh_cn"],
            zh_tw=names["zh_tw"],
            ja=names["ja"],
        ))
    return tuple(found)


def _aliases(npc: NpcMatch) -> tuple[str, ...]:
    seen: list[str] = []
    for value in (npc.en, npc.zh_cn, npc.zh_tw, npc.ja):
        if value and value not in seen and value != "/":
            seen.append(value)
    return tuple(seen)


def _latin_hit(text: str, alias: str) -> bool:
    if len(alias) < 3:
        return False
    return re.search(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", text, re.IGNORECASE) is not None


def match_neighbor(text: str) -> NpcMatch | None:
    """Longest official name contained in ``text``, or None."""
    if not text or not text.strip():
        return None
    best: NpcMatch | None = None
    best_len = 0
    best_alias = ""
    for npc in neighbor_names():
        for alias in _aliases(npc):
            if len(alias) < 2:
                continue
            hit = _latin_hit(text, alias) if _LATIN_RE.search(alias) else alias in text
            if hit and len(alias) > best_len:
                best = NpcMatch(alias, npc.en, npc.zh_cn, npc.zh_tw, npc.ja)
                best_len = len(alias)
                best_alias = alias
    del best_alias
    return best
