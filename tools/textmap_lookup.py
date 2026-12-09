#!/usr/bin/env python3
"""Map the Chinese strings MaaPetit matches on screen to the game's official translations.

MaaPetit recognises the game UI by OCR keywords written against the Simplified Chinese
client. The game's own TextMap (one JSON per language, keyed by a shared hash) holds the
official wording for every string, so each Chinese keyword can be looked up by exact
text and translated without guessing.

Usage (from the repository root):

    python tools/textmap_lookup.py                       # print coverage summary
    python tools/textmap_lookup.py --report docs/english-client/textmap-coverage.md
    python tools/textmap_lookup.py --write-table         # regenerate resource/data/game_text.json

The TextMap source defaults to data/CozyGameData/TextMap (see data/README.md).
Only exact (normalised) matches are written to the runtime table; keywords that only
appear inside longer game strings, or not at all, are listed for a human to resolve.
Hand-checked entries live in tools/game_text_overrides.json; a language list there
replaces the generated one for that keyword.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEXTMAP = ROOT / "data" / "CozyGameData" / "TextMap"
DEFAULT_TABLE = ROOT / "resource" / "data" / "game_text.json"
OVERRIDES = ROOT / "tools" / "game_text_overrides.json"

# TextMap file suffix -> key used in resource/data/game_text.json.
# Only scripts the bundled PaddleOCR recogniser can read are useful (CJK, kana, Latin).
LANGS = {"EN": "en", "CHT": "zh_tw", "JP": "ja"}
ALL_LANGS = ("EN", "CHT", "JP", "KR", "DE", "ES", "FR", "ID", "IT", "PT", "RU", "TH", "TR", "VI")

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
REGEX_META_RE = re.compile(r"[.*+?^$|()\[\]{}\\]")
LAYOUT_RE = re.compile(r"\[LAYOUT_TOUCH#([^\]]*)\]\[LAYOUT_KEYMOUSE#([^\]]*)\]")
LAYOUT_ANY_RE = re.compile(r"\[LAYOUT_(?:KEYMOUSE|TOUCH|PS|XBOX)#([^\]]*)\]")
TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")
LOG_CALLS = {
    "log", "_log", "info", "warning", "warn", "error", "debug", "exception", "print",
    "LogMessageAction", "set_status", "report", "notify", "_notify", "emit", "status",
    "RuntimeError", "ValueError", "TypeError", "Exception", "KeyError", "_fail", "fail",
}
MAX_KEYWORD_LEN = 16


def clean_game_text(text: str) -> str:
    """Render a TextMap string the way the PC (keyboard/mouse) client shows it."""
    text = LAYOUT_RE.sub(lambda m: m.group(2), text)
    text = LAYOUT_ANY_RE.sub(lambda m: m.group(1), text)
    text = TAG_RE.sub("", text)
    text = text.replace("\\n", "\n")
    return unicodedata.normalize("NFKC", text).strip()


def norm_key(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


# --------------------------------------------------------------------------- extraction
@dataclass
class Keyword:
    text: str
    regex: bool = False
    sources: list[str] = field(default_factory=list)


def _split_regex(pattern: str) -> list[tuple[str, bool]]:
    parts = [p for p in pattern.split("|") if p]
    out = []
    for part in parts:
        bare = part.strip("^$")
        out.append((bare, bool(REGEX_META_RE.search(bare))))
    return out


def extract_pipeline(root: Path) -> list[tuple[str, bool, str]]:
    found = []
    for path in sorted((root / "resource" / "pipeline").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for node, body in data.items():
            if not isinstance(body, dict):
                continue
            expected = body.get("expected")
            values = expected if isinstance(expected, list) else [expected] if isinstance(expected, str) else []
            for value in values:
                for text, is_regex in _split_regex(value):
                    if CJK_RE.search(text):
                        found.append((text, is_regex, f"{path.relative_to(root).as_posix()}#{node}"))
    return found


class _AgentVisitor(ast.NodeVisitor):
    def __init__(self, rel: str):
        self.rel = rel
        self.found: list[tuple[str, bool, str]] = []
        self._skip: set[int] = set()

    def visit_Call(self, node: ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
        if name in LOG_CALLS:
            for sub in ast.walk(node):
                self._skip.add(id(sub))
        regex_call = any(kw.arg == "regex" and isinstance(kw.value, ast.Constant) and kw.value.value for kw in node.keywords)
        if regex_call:
            for arg in node.args[:1]:
                for sub in ast.walk(arg):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        self._skip.add(id(sub))
                        for text, _ in _split_regex(sub.value):
                            if CJK_RE.search(text):
                                self.found.append((text, True, f"{self.rel}:{sub.lineno}"))
        self.generic_visit(node)

    def visit_JoinedStr(self, node):
        for sub in ast.walk(node):
            self._skip.add(id(sub))

    def visit_FunctionDef(self, node):
        self._skip_docstring(node)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self._skip_docstring(node)
        self.generic_visit(node)

    def visit_Module(self, node):
        self._skip_docstring(node)
        self.generic_visit(node)

    def _skip_docstring(self, node):
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            self._skip.add(id(body[0].value))

    def visit_Constant(self, node: ast.Constant):
        if id(node) in self._skip or not isinstance(node.value, str):
            return
        value = node.value
        if not CJK_RE.search(value) or len(value) > MAX_KEYWORD_LEN:
            return
        if any(ch in value for ch in "，。：；！？\n%") and len(value) > 6:
            return  # prose / log fragments, not on-screen keywords
        self.found.append((value, False, f"{self.rel}:{node.lineno}"))


def extract_agent(root: Path) -> list[tuple[str, bool, str]]:
    found = []
    for path in sorted((root / "agent").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        visitor = _AgentVisitor(rel)
        # Two passes so skips registered by parents (log calls) apply before constants.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
                if name in LOG_CALLS:
                    for sub in ast.walk(node):
                        visitor._skip.add(id(sub))
            if isinstance(node, ast.JoinedStr):
                for sub in ast.walk(node):
                    visitor._skip.add(id(sub))
        visitor.visit(tree)
        found.extend(visitor.found)
    return found


def collect_keywords(root: Path) -> dict[str, Keyword]:
    keywords: dict[str, Keyword] = {}
    for text, is_regex, source in extract_pipeline(root) + extract_agent(root):
        kw = keywords.setdefault(text, Keyword(text=text, regex=is_regex))
        kw.regex = kw.regex or is_regex
        kw.sources.append(source)
    return keywords


# --------------------------------------------------------------------------- lookup
class TextMap:
    def __init__(self, folder: Path, langs=ALL_LANGS):
        self.folder = folder
        self.chs = self._load("CHS")
        self.langs = {lang: self._load(lang) for lang in langs}
        self.by_text: dict[str, list[str]] = defaultdict(list)
        for key, text in self.chs.items():
            self.by_text[norm_key(clean_game_text(text))].append(key)

    def _load(self, lang: str) -> dict[str, str]:
        path = self.folder / f"TextMap{lang}.json"
        if not path.is_file():
            raise SystemExit(f"TextMap not found: {path} (see data/README.md)")
        return json.loads(path.read_text(encoding="utf-8"))

    def translations(self, hashes: list[str], lang: str) -> list[str]:
        seen: dict[str, None] = {}
        table = self.langs[lang]
        for h in hashes:
            value = table.get(h)
            if value:
                seen.setdefault(clean_game_text(value), None)
        return [v for v in seen if v]

    def containing(self, text: str, limit: int = 3) -> list[tuple[str, str]]:
        """Shortest CHS strings that contain `text` (suggestions for a human)."""
        needle = norm_key(text)
        hits = [(k, t) for t, keys in self.by_text.items() if needle in t for k in keys[:1]]
        hits.sort(key=lambda kt: len(kt[1]))
        return hits[:limit]


def classify(keywords: dict[str, Keyword], tm: TextMap, langs=tuple(LANGS)) -> dict[str, dict]:
    result = {}
    for text, kw in sorted(keywords.items()):
        entry: dict = {"sources": kw.sources, "regex": kw.regex}
        hashes = [] if kw.regex else tm.by_text.get(norm_key(text), [])
        if hashes:
            entry["hashes"] = hashes[:20]
            entry["translations"] = {lang: tm.translations(hashes, lang) for lang in langs}
            en = entry["translations"].get("EN", [])
            entry["status"] = "exact" if len(en) == 1 else "exact-ambiguous" if en else "exact-no-en"
        else:
            suggestions = tm.containing(text) if not kw.regex else []
            entry["status"] = "regex" if kw.regex else "partial" if suggestions else "missing"
            entry["suggestions"] = [
                {"hash": h, "zh": t, "en": clean_game_text(tm.langs["EN"].get(h, ""))} for h, t in suggestions
            ]
        result[text] = entry
    return result


def build_table(classified: dict[str, dict], overrides: dict[str, dict]) -> dict:
    """Runtime table: zh keyword -> {lang: [variants]} for exact matches + overrides."""
    entries: dict[str, dict[str, list[str]]] = {}
    for text, entry in classified.items():
        if not entry["status"].startswith("exact"):
            continue
        variants = {}
        for lang, key in LANGS.items():
            values = [v for v in entry["translations"].get(lang, []) if v and v != text and "\n" not in v]
            # Drop long sentences: they are never matched as a whole by OCR substring checks.
            values = [v for v in values if len(v) <= 48][:6]
            if values:
                variants[key] = values
        if variants:
            entries[text] = variants
    for text, variants in overrides.items():
        if text.startswith("_"):
            continue
        merged = entries.setdefault(text, {})
        for key, values in variants.items():
            merged[key] = list(dict.fromkeys(values))  # hand-checked list replaces generated
    return {
        "_comment": (
            "Generated by tools/textmap_lookup.py from the game's TextMap plus "
            "tools/game_text_overrides.json. Maps each Simplified Chinese OCR keyword to the "
            "official wording in other client languages. Do not edit by hand; edit the overrides."
        ),
        "languages": sorted(set(LANGS.values())),
        "entries": dict(sorted(entries.items())),
    }


def write_report(path: Path, classified: dict[str, dict], counts: dict[str, int]) -> None:
    lines = ["# TextMap coverage for MaaPetit OCR keywords", ""]
    lines.append("Generated by `python tools/textmap_lookup.py --report`. Statuses:")
    lines.append("")
    lines += [
        "- **exact**: the keyword is a whole game string with one English rendering.",
        "- **exact-ambiguous**: whole game string, several English renderings (all are kept).",
        "- **partial**: only appears inside longer game strings; a human must choose the fragment.",
        "- **regex**: a regular expression; translate by hand.",
        "- **missing**: not found in TextMap (custom wording, OCR variant, or not game text).",
        "",
        "| status | count |", "| --- | ---: |",
    ]
    lines += [f"| {k} | {v} |" for k, v in counts.items()]
    lines.append("")
    for status in ("exact", "exact-ambiguous", "exact-no-en", "partial", "regex", "missing"):
        rows = [(t, e) for t, e in classified.items() if e["status"] == status]
        if not rows:
            continue
        lines += [f"## {status} ({len(rows)})", "", "| zh | en | where |", "| --- | --- | --- |"]
        for text, entry in rows:
            if "translations" in entry:
                en = " / ".join(entry["translations"].get("EN", [])[:4])
            else:
                en = " / ".join(f"{s['en']} (⊃ {s['zh']})" for s in entry.get("suggestions", [])[:2])
            en = en.replace("|", "\\|").replace("\n", " ")
            where = ", ".join(sorted(set(s.split(":")[0].split("#")[0] for s in entry["sources"])))
            zh = text.replace("|", "\\|")
            lines.append(f"| {zh} | {en} | {where} |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--textmap", type=Path, default=DEFAULT_TEXTMAP)
    ap.add_argument("--report", type=Path, help="write a Markdown coverage report")
    ap.add_argument("--json", type=Path, help="write the full classification as JSON")
    ap.add_argument("--write-table", nargs="?", const=DEFAULT_TABLE, type=Path, help="write the runtime table")
    ap.add_argument("--lookup", nargs="+", help="look up specific Chinese strings and print all languages")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tm = TextMap(args.textmap)

    if args.lookup:
        for text in args.lookup:
            hashes = tm.by_text.get(norm_key(text), [])
            print(f"{text}: {len(hashes)} hash(es)")
            for lang in ALL_LANGS:
                print(f"  {lang}: {tm.translations(hashes, lang)}")
            if not hashes:
                for h, t in tm.containing(text, limit=5):
                    print(f"  ⊃ {t!r} -> {clean_game_text(tm.langs['EN'].get(h, ''))!r}")
        return 0

    keywords = collect_keywords(ROOT)
    classified = classify(keywords, tm)
    counts: dict[str, int] = defaultdict(int)
    for entry in classified.values():
        counts[entry["status"]] += 1
    counts = dict(sorted(counts.items()))
    total = sum(counts.values())
    print(f"keywords: {total}")
    for k, v in counts.items():
        print(f"  {k:16s} {v:5d}  ({v / total:.0%})")

    if args.report:
        write_report(args.report, classified, counts)
        print(f"report -> {args.report}")
    if args.json:
        args.json.write_text(
            json.dumps(classified, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n",
        )
    if args.write_table:
        overrides = json.loads(OVERRIDES.read_text(encoding="utf-8")) if OVERRIDES.is_file() else {}
        table = build_table(classified, overrides)
        args.write_table.write_text(
            json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n",
        )
        print(f"table -> {args.write_table} ({len(table['entries'])} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
