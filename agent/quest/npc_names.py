"""Official neighbor names from BNpcCfg and the game TextMap.

Quest objectives are matched against English, Simplified Chinese, Traditional
Chinese, and Japanese. The form that appears in the objective is what map
navigation searches for, because that is the name the current client draws.

Release packages do not ship ``data/``, so the names come from
``resource/data/neighbor_names.json`` (written by ``tools/neighbor_table.py``).
The datamine is only read when that table is missing, as in a bare checkout.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import json
import re
from pathlib import Path

from quest.objective import split_glued_words


_ROOT = Path(__file__).resolve().parents[2]
_TABLE = _ROOT / "resource" / "data" / "neighbor_names.json"
_DATA = _ROOT / "data" / "CozyGameData"
_LATIN_RE = re.compile(r"[A-Za-z]")
_NAME_AFTER_RE = re.compile(
    r"\b(?:talk to|speak to|speak with|find|visit|meet|go to|ask|give|deliver|bring|show|return to)\s+([A-Za-z][A-Za-z'-]{2,})",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
_FUZZY_MIN = 0.8
_TEXTMAPS = {
    "en": "TextMapEN.json",
    "zh_cn": "TextMapCHS.json",
    "zh_tw": "TextMapCHT.json",
    "ja": "TextMapJP.json",
}
# Same rule as tools/neighbor_table.py, for the datamine fallback.
_NAVIGABLE_IDENTITIES = {1, 2}
_MAX_NAVIGABLE_ID = 60000


@dataclass(frozen=True)
class NpcMatch:
    """One neighbor named by the quest objective."""

    name: str
    en: str
    zh_cn: str
    zh_tw: str
    ja: str
    npc_id: int = 0
    navigable: bool = True


@dataclass(frozen=True)
class NameScore:
    """One candidate considered for an objective, for the log."""

    name: str
    npc_id: int
    score: float
    how: str  # "exact" or "fuzzy"


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _from_table(raw) -> tuple[NpcMatch, ...]:
    rows = raw.get("neighbors") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        return ()
    found: list[NpcMatch] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        names = {lang: str(row.get(lang) or "").strip() for lang in _TEXTMAPS}
        if not any(names.values()):
            continue
        found.append(NpcMatch(
            name=names["en"] or names["zh_cn"] or names["zh_tw"] or names["ja"],
            npc_id=int(row.get("id") or 0),
            navigable=bool(row.get("navigable", True)),
            **names,
        ))
    return tuple(found)


def _from_datamine() -> tuple[NpcMatch, ...]:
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
        npc_id = int(row.get("id") or 0)
        identity = int(row.get("identitytype") or 0)
        found.append(NpcMatch(
            name=names["en"] or names["zh_cn"] or names["zh_tw"] or names["ja"],
            npc_id=npc_id,
            navigable=identity in _NAVIGABLE_IDENTITIES and npc_id < _MAX_NAVIGABLE_ID,
            **names,
        ))
    return tuple(found)


@lru_cache(maxsize=1)
def _loaded() -> tuple[str, tuple[NpcMatch, ...]]:
    table = _from_table(_load_json(_TABLE))
    if table:
        return ("table", table)
    mined = _from_datamine()
    if mined:
        return ("datamine", mined)
    return ("missing", ())


def name_source() -> str:
    """``table``, ``datamine``, or ``missing`` (no names: nothing can match)."""
    return _loaded()[0]


def neighbor_names(*, navigable_only: bool = False) -> tuple[NpcMatch, ...]:
    """Every BNpcCfg neighbor that has a TextMap name. Empty when no table is present."""
    names = _loaded()[1]
    if navigable_only:
        return tuple(npc for npc in names if npc.navigable)
    return names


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


def _as_hit(npc: NpcMatch, alias: str) -> NpcMatch:
    return NpcMatch(alias, npc.en, npc.zh_cn, npc.zh_tw, npc.ja, npc.npc_id, npc.navigable)


def _exact_neighbor(text: str, pool: tuple[NpcMatch, ...]) -> NpcMatch | None:
    best: NpcMatch | None = None
    best_len = 0
    for npc in pool:
        for alias in _aliases(npc):
            if len(alias) < 2:
                continue
            hit = _latin_hit(text, alias) if _LATIN_RE.search(alias) else alias in text
            if hit and len(alias) > best_len:
                best = _as_hit(npc, alias)
                best_len = len(alias)
    return best


def _tokens(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    lead = _NAME_AFTER_RE.search(text)
    if lead:
        tokens = [lead.group(1), *tokens]
    return tokens


def _fuzzy_ratio(token: str, name: str) -> float:
    return SequenceMatcher(None, token.casefold(), name.casefold()).ratio()


def _fuzzy_neighbor(text: str, pool: tuple[NpcMatch, ...]) -> NpcMatch | None:
    """OCR slips one letter ('Mobal' for Mobai). Length must stay close."""
    tokens = _tokens(text)
    best: NpcMatch | None = None
    best_ratio = 0.0
    for npc in pool:
        if len(npc.en) < 4:
            continue
        for token in tokens:
            if abs(len(token) - len(npc.en)) > 1:
                continue
            ratio = _fuzzy_ratio(token, npc.en)
            if ratio >= _FUZZY_MIN and ratio > best_ratio:
                best = _as_hit(npc, npc.en)
                best_ratio = ratio
    return best


def match_neighbor(text: str, *, navigable_only: bool = True) -> NpcMatch | None:
    """Longest official name in ``text``, or a close English misspelling.

    Only neighbors the map lists are considered by default, so a shopkeeper
    such as Melon or Max cannot be read out of ordinary words.
    """
    if not text or not text.strip():
        return None
    text = split_glued_words(text)
    pool = neighbor_names(navigable_only=navigable_only)
    exact = _exact_neighbor(text, pool)
    if exact is not None:
        return exact
    return _fuzzy_neighbor(text, pool)


def match_neighbor_lines(lines, *, navigable_only: bool = True) -> NpcMatch | None:
    """Try each tracker line (step first), then all lines joined."""
    cleaned = [str(line) for line in lines if line and str(line).strip()]
    for line in cleaned:
        hit = match_neighbor(line, navigable_only=navigable_only)
        if hit is not None:
            return hit
    if len(cleaned) > 1:
        return match_neighbor(" ".join(cleaned), navigable_only=navigable_only)
    return None


def rank_neighbors(text: str, *, limit: int = 3, navigable_only: bool = True) -> list[NameScore]:
    """Best-scoring names for ``text``: exact hits score 1.0, others their closest token ratio."""
    if not text or not text.strip():
        return []
    text = split_glued_words(text)
    tokens = _tokens(text)
    scored: list[NameScore] = []
    for npc in neighbor_names(navigable_only=navigable_only):
        best = 0.0
        how = "fuzzy"
        for alias in _aliases(npc):
            hit = _latin_hit(text, alias) if _LATIN_RE.search(alias) else (len(alias) >= 2 and alias in text)
            if hit:
                best, how = 1.0, "exact"
                break
        if how != "exact" and npc.en:
            for token in tokens:
                best = max(best, _fuzzy_ratio(token, npc.en))
        scored.append(NameScore(npc.name, npc.npc_id, round(best, 2), how))
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[: max(0, int(limit))]


def format_candidates(scores: list[NameScore]) -> str:
    if not scores:
        return "none"
    return ", ".join(f"{item.name} {item.score:.2f} ({item.how})" for item in scores)
