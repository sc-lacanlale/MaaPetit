"""Show agent log lines in English when the MXU UI language is English.

``PI_CLIENT_LANGUAGE`` is set by MXU from the interface language
(``en_us``, and also ``ja_jp`` / ``ko_kr``, which currently share the English
interface file). Chinese UI languages and an unset variable keep the Chinese
string, so existing behavior does not change.
"""
from __future__ import annotations

import os
import re


_EN_LANGS = {"en_us", "en", "ja_jp", "ko_kr"}

# Exact Chinese log lines that tasks emit without interpolation.
_EXACT: dict[str, str] = {
    "已进入《星布谷地》游戏主页。": "Entered the Petit Planet home screen.",
    "检测到标题界面「开始游戏」，正在点击……": "Title screen Start Game found, clicking…",
    "检测到「进入游戏」，正在进入游戏主页……": "Enter Game found, entering the home screen…",
    "检测到资源更新完成重启提示，已点击确认。": "Update-finished restart prompt found, clicked confirm.",
    "检测到游戏内资源更新提示，已点击确认更新。": "In-game resource update prompt found, clicked confirm.",
    "检测到账号登录弹窗，请手动完成登录后程序将继续自动进入游戏。":
        "Account login is on screen. Finish it manually and the task will continue.",
    "等待《星布谷地》进入游戏主页超时，请检查登录或更新提示。":
        "Timed out waiting for the home screen. Check login or update prompts.",
}

_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"正在检测《星布谷地》启动与主页状态（超时上限 (\d+) 秒）……"),
        r"Checking Petit Planet startup and the home screen (timeout \1s)…",
    ),
)


def english_logs() -> bool:
    lang = os.environ.get("PI_CLIENT_LANGUAGE", "").strip().lower().replace("-", "_")
    return lang in _EN_LANGS or lang.startswith("en_")


def localize_log(text: str) -> str:
    """Return ``text`` unchanged for Chinese UI, or an English line when one is known."""
    if not text or not english_logs():
        return text
    exact = _EXACT.get(text)
    if exact is not None:
        return exact
    for pattern, replacement in _RULES:
        updated, count = pattern.subn(replacement, text, count=1)
        if count:
            return updated
    return text


def say(runtime, zh: str, en: str) -> None:
    """Log ``zh`` or ``en`` depending on the UI language."""
    runtime.log(en if english_logs() else zh)
