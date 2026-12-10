"""Show agent log lines in English when the MXU UI language is English.

``PI_CLIENT_LANGUAGE`` is set by MXU from the interface language
(``en_us``, and also ``ja_jp`` / ``ko_kr``, which share the English
interface file). Chinese UI languages and an unset variable keep the
Chinese string.

Templates live in ``resource/i18n/agent_log_en.json``. A template may
contain ``{0}``, ``{1}``, … in the same order the f-string interpolates
them. The English line may mention those numbers in any order.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

_EN_LANGS = {"en_us", "en", "ja_jp", "ko_kr"}
_CATALOG = Path(__file__).resolve().parents[1] / "resource" / "i18n" / "agent_log_en.json"
_PLACEHOLDER = re.compile(r"\{(\d+)\}")


def english_logs() -> bool:
    lang = os.environ.get("PI_CLIENT_LANGUAGE", "").strip().lower().replace("-", "_")
    return lang in _EN_LANGS or lang.startswith("en_")


@lru_cache(maxsize=1)
def _entries() -> tuple[tuple[str, str, re.Pattern[str], tuple[str, ...]], ...]:
    try:
        raw = json.loads(_CATALOG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    compiled = []
    for zh, en in raw.items():
        if not isinstance(zh, str) or not isinstance(en, str):
            continue
        numbers = _PLACEHOLDER.findall(zh)
        if not numbers:
            compiled.append((zh, en, re.compile("^" + re.escape(zh) + "$"), ()))
            continue
        parts = _PLACEHOLDER.split(zh)
        pattern = []
        for index, part in enumerate(parts):
            if index % 2 == 0:
                pattern.append(re.escape(part))
            else:
                # Empty interpolations (a missing suffix) must still match.
                pattern.append("(.*?)")
        compiled.append((zh, en, re.compile("^" + "".join(pattern) + "$", re.DOTALL), tuple(numbers)))
    compiled.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(compiled)


def _translate(text: str, depth: int = 0) -> str:
    """Replace one catalog template. Captured pieces are translated again."""
    if not text or depth > 8:
        return text
    for _zh, en, pattern, numbers in _entries():
        match = pattern.fullmatch(text)
        if match is None:
            continue
        if not numbers:
            return en
        values = {
            numbers[i]: _translate(match.group(i + 1), depth + 1)
            for i in range(len(numbers))
        }
        return _PLACEHOLDER.sub(lambda found: values.get(found.group(1), found.group(0)), en)
    if depth >= 6:
        return text
    # A joined list of whole sentences will not match one template. Splice
    # longer fixed phrases; short words stay exact-match only.
    updated = text
    for zh, en, _pattern, numbers in _entries():
        if numbers or len(zh) < 8 or zh not in updated:
            continue
        updated = updated.replace(zh, en)
    return updated


def localize_log(text: str) -> str:
    """Return ``text`` unchanged for Chinese UI, or the English line when one exists."""
    if not text or not english_logs():
        return text
    return _translate(text)


def say(runtime, zh: str, en: str) -> None:
    """Log ``zh`` or ``en`` depending on the UI language."""
    runtime.log(en if english_logs() else zh)


def reload() -> None:
    """Drop the cached catalog (tests)."""
    _entries.cache_clear()
