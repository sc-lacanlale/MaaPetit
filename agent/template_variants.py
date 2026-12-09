"""Per-language image templates next to the Simplified Chinese crops.

Text-bearing templates keep their historical filenames (`cook_start_btn.png`).
Dropping in a sibling with a language suffix makes that client match too:

- `cook_start_btn_en.png`
- `cook_start_btn_zh_tw.png`
- `cook_start_btn_ja.png`

The Chinese file stays the fallback. When `MAAPETIT_GAME_TEXT_LANGS` is set,
only those language suffixes are added; the Chinese file is still included.
Matchers that need a bigger English crop can expand the search window for a
template that does not fit the original region. A template that already fits
keeps that region exactly, so Chinese matching is unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path

# Suffix on `stem_<lang>.png`. Keys match resource/data/game_text.json.
VARIANT_LANGS = ("en", "zh_tw", "ja")
LANG_ENV = "MAAPETIT_GAME_TEXT_LANGS"

# Templates whose pixels contain Simplified Chinese UI text.
# Language-neutral icons (keys, fish silhouettes, host poses) are not listed.
TEXT_TEMPLATES = (
    "exploration/cook_explore_btn.png",
    "exploration/cook_start_btn.png",
    "exploration/cook_hq_title.png",
    "exploration/cook_hq_cancel.png",
    "exploration/cook_reward_title.png",
    "exploration/cook_reward_continue.png",
    "exploration/food_no_stamina.png",
    "exploration/pickup_text.png",
    "rhythm/banner_listen.png",
    "rhythm/banner_play.png",
)


def active_variant_langs() -> tuple[str, ...]:
    """Language suffixes to try, in preference order. Empty env means all of them."""
    raw = os.environ.get(LANG_ENV, "")
    wanted = [part.strip().lower().replace("-", "_") for part in raw.split(",") if part.strip()]
    alias = {"cht": "zh_tw", "zh_hant": "zh_tw", "jp": "ja", "en_us": "en", "english": "en"}
    if not wanted:
        return VARIANT_LANGS
    ordered: list[str] = []
    for name in wanted:
        lang = alias.get(name, name)
        if lang in VARIANT_LANGS and lang not in ordered:
            ordered.append(lang)
    return tuple(ordered)


def template_candidates(path: Path) -> list[Path]:
    """Existing files for `path`: the Chinese crop first, then language variants.

    `foo_en.png` is not treated as a base, so it does not grow a `foo_en_en.png`.
    """
    found: list[Path] = []
    if path.is_file():
        found.append(path)
    stem = path.stem
    if any(stem.endswith(f"_{lang}") for lang in VARIANT_LANGS):
        return found
    for lang in active_variant_langs():
        variant = path.with_name(f"{stem}_{lang}{path.suffix}")
        if variant.is_file() and variant not in found:
            found.append(variant)
    return found


def expand_template_names(image_root: Path, names: list[str]) -> list[str]:
    """Pipeline template names plus any language variants that exist on disk."""
    found: list[str] = []
    for name in names:
        for candidate in template_candidates(image_root / name):
            shown = candidate.relative_to(image_root).as_posix()
            if shown not in found:
                found.append(shown)
    return found


def search_roi(
    roi: tuple[int, int, int, int],
    template_hw: tuple[int, int],
    frame_hw: tuple[int, int],
    *,
    allow_expand: bool,
) -> tuple[int, int, int, int] | None:
    """Region to search for one template.

    When the template fits in `roi`, that exact region is returned. A larger
    language crop expands the window, centered on `roi`, only if `allow_expand`.
    """
    x, y, w, h = (int(v) for v in roi)
    th, tw = (int(v) for v in template_hw)
    fh, fw = (int(v) for v in frame_hw)
    if w <= 0 or h <= 0 or th <= 0 or tw <= 0 or fh <= 0 or fw <= 0:
        return None
    if tw <= w and th <= h:
        if x < 0 or y < 0 or x + w > fw or y + h > fh:
            return None
        return (x, y, w, h)
    if not allow_expand:
        return None
    sw = min(fw, max(w, tw + 4))
    sh = min(fh, max(h, th + 4))
    if tw > sw or th > sh:
        return None
    sx = int(max(0, min(fw - sw, round(x + w / 2 - sw / 2))))
    sy = int(max(0, min(fh - sh, round(y + h / 2 - sh / 2))))
    return (sx, sy, sw, sh)


def missing_text_variants(image_root: Path, lang: str) -> list[str]:
    """Chinese text templates that have no `<lang>` sibling yet."""
    if lang not in VARIANT_LANGS:
        return []
    missing: list[str] = []
    for rel in TEXT_TEMPLATES:
        base = image_root / rel
        variant = base.with_name(f"{base.stem}_{lang}{base.suffix}")
        if base.is_file() and not variant.is_file():
            missing.append(variant.relative_to(image_root).as_posix())
    return missing
