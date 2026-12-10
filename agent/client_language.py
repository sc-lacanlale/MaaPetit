"""Guess the client language from a HUD OCR hit and warn about missing templates.

Simplified Chinese stays silent. English, Traditional Chinese, and Japanese
produce one log line listing text templates that still have no language crop.
"""
from __future__ import annotations

from collections.abc import Iterable
import re

from daily.runtime import RESOURCE
from log_i18n import english_logs
from template_variants import missing_text_variants

# Traditional characters that do not appear in the simplified HUD keywords we match.
_TRADITIONAL_RE = re.compile("[動門貝車雲馬頁風飛書長廣絲網訂單絡魚東紅藍黃銀麗點線鱗雙條頭體烏]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_LANG_LABELS = {
    "en": "英文",
    "zh_tw": "繁体中文",
    "ja": "日文",
}

_warned = False


def client_language_from_text(text: str) -> str | None:
    """`'en'`, `'zh_tw'`, `'ja'`, `'zh'`, or None when the line is not UI text.

    Simplified Chinese returns `'zh'` so callers can skip the template warning.
    """
    if not text:
        return None
    if _KANA_RE.search(text):
        return "ja"
    if _CJK_RE.search(text):
        if _TRADITIONAL_RE.search(text):
            return "zh_tw"
        return "zh"
    if _LATIN_RE.search(text):
        return "en"
    return None


def template_warning(text: str, *, image_root=None) -> str | None:
    """One-line warning when `text` looks like a non-Chinese HUD and crops are missing."""
    lang = client_language_from_text(text)
    if lang is None or lang == "zh":
        return None
    root = RESOURCE / "image" if image_root is None else image_root
    missing = missing_text_variants(root, lang)
    if not missing:
        return None
    listed = ", ".join(missing)
    if english_logs():
        label = {"en": "English", "zh_tw": "Traditional Chinese", "ja": "Japanese"}.get(lang, lang)
        return (
            f"{label} client detected. These text templates have no matching image yet, "
            f"so those features cannot recognize the screen until the files are added: {listed}"
        )
    label = _LANG_LABELS.get(lang, lang)
    listed_zh = "、".join(missing)
    return f"检测到{label}客户端，这些带文字的模板还没有对应图片，相关功能在放上文件前无法识别：{listed_zh}"


def warn_missing_templates(runtime, texts: Iterable[str]) -> None:
    """Log at most once per process. Simplified Chinese does not log."""
    global _warned
    if _warned:
        return
    for text in texts:
        if not isinstance(text, str):
            continue
        message = template_warning(text)
        if message is None:
            if client_language_from_text(text) == "zh":
                _warned = True
                return
            continue
        _warned = True
        runtime.log(message)
        return


def reset_template_warning() -> None:
    """Tests only."""
    global _warned
    _warned = False
