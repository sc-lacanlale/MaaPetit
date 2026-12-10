"""English-client keyword support: game_text table, matcher rules and call-site wiring."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()
import game_text  # noqa: E402
from daily.catalog import classify_daily_mission  # noqa: E402
from daily.runtime import OCRHit, Runtime  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _rt(*texts: str) -> SimpleNamespace:
    hits = [OCRHit(t, (100, 100 + i * 30, 120, 24)) for i, t in enumerate(texts)]
    return SimpleNamespace(ocr=lambda **_kw: hits)


class GameTextTableTests(unittest.TestCase):
    def test_table_is_well_formed(self) -> None:
        raw = json.loads((ROOT / "resource" / "data" / "game_text.json").read_text(encoding="utf-8"))
        self.assertIn("entries", raw)
        self.assertGreater(len(raw["entries"]), 100)
        for zh, per_lang in raw["entries"].items():
            self.assertRegex(zh, CJK_RE)
            for lang, values in per_lang.items():
                self.assertIn(lang, raw["languages"])
                self.assertIsInstance(values, list)
                self.assertTrue(all(isinstance(v, str) and v.strip() for v in values), zh)

    def test_overrides_are_applied(self) -> None:
        overrides = json.loads((ROOT / "tools" / "game_text_overrides.json").read_text(encoding="utf-8"))
        for zh, per_lang in overrides.items():
            if zh.startswith("_"):
                continue
            for lang, values in per_lang.items():
                if lang == "en":
                    self.assertEqual(list(game_text.translations(zh))[: len(values)], values, zh)

    def test_official_names_for_daily_claim_screens(self) -> None:
        for zh, en in (
            ("活动中心", "Event Center"),
            ("飞件箱", "PuffPost Box"),
            ("领取全部", "Claim All"),
            ("删除已读", "Delete Read"),
            ("每日足迹行为", "Daily Footprints"),
            ("万象收藏", "Omnidex"),
            ("获得物品", "Item Obtained"),
        ):
            with self.subTest(zh=zh):
                self.assertIn(en, game_text.translations(zh))


class MatcherTests(unittest.TestCase):
    def test_latin_variants_respect_word_boundaries(self) -> None:
        self.assertTrue(game_text.text_has("Go", "前往"))
        self.assertFalse(game_text.text_has("Good morning", "前往"))
        self.assertFalse(game_text.text_has("Claimed", "领取"))
        self.assertTrue(game_text.text_has("CLAIM", "领取"))

    def test_spaceless_ocr_still_matches_long_variants(self) -> None:
        self.assertTrue(game_text.text_has("ClaimAll", "领取全部"))
        self.assertTrue(game_text.text_has("EventCenter", "活动中心"))
        self.assertTrue(game_text.text_has("Event  Center", "活动中心", exact=True))
        self.assertTrue(game_text.text_has("MakeUp", "补签"))

    def test_spaceless_match_does_not_eat_longer_words(self) -> None:
        self.assertFalse(game_text.text_has("Redemption code", "兑换"))
        self.assertFalse(game_text.text_has("Purchased", "购买"))
        self.assertTrue(game_text.text_has("Redeem", "兑换"))
        self.assertTrue(game_text.text_has("Purchase", "购买"))

    def test_chinese_behaviour_is_unchanged(self) -> None:
        self.assertTrue(game_text.text_has("一键领取奖励", "领取"))
        self.assertFalse(game_text.text_has("领取", "领取奖励"))

    def test_forbidden_button_lists_do_not_block_claim(self) -> None:
        from action.claim_tasks import FORBIDDEN_BUTTON_KEYWORDS, SAFE_CLAIM_KEYWORDS

        self.assertFalse(game_text.text_has_any("Claim", FORBIDDEN_BUTTON_KEYWORDS))
        self.assertFalse(game_text.text_has_any("Claim All", FORBIDDEN_BUTTON_KEYWORDS))
        self.assertTrue(game_text.text_has_any("Claim All", SAFE_CLAIM_KEYWORDS))
        for danger in ("Buy", "Top-Up", "Redeem", "Go", "Unlock"):
            with self.subTest(danger=danger):
                self.assertTrue(game_text.text_has_any(danger, FORBIDDEN_BUTTON_KEYWORDS))

    def test_popup_dismiss_never_matches_toggle_off(self) -> None:
        self.assertFalse(game_text.text_has("Off", "关闭"))
        self.assertTrue(game_text.text_has("Close", "关闭"))


class RuntimeFindTextTests(unittest.TestCase):
    def test_chinese_pattern_finds_english_hit(self) -> None:
        rt = _rt("Settings", "Event Center")
        hit = Runtime.find_text(rt, "活动中心")
        self.assertIsNotNone(hit)
        self.assertEqual(hit.text, "Event Center")

    def test_chinese_hit_still_preferred(self) -> None:
        rt = _rt("Event Center", "活动中心")
        self.assertEqual(Runtime.find_text(rt, "活动中心").text, "活动中心")

    def test_exact_matching_for_translated_buttons(self) -> None:
        self.assertIsNotNone(Runtime.find_text(_rt("OK"), "确认", exact=True))
        self.assertIsNone(Runtime.find_text(_rt("OK, see you"), "确认", exact=True))

    def test_regex_patterns_are_not_expanded(self) -> None:
        self.assertIsNone(Runtime.find_text(_rt("Event Center"), "活动.*", regex=True))

    def test_english_name_finds_the_chinese_label(self) -> None:
        self.assertEqual(Runtime.find_text(_rt("艾莎莎尼"), "Elsasani").text, "艾莎莎尼")
        self.assertIn("艾莎莎尼", game_text.keywords_for_text("Elsasani"))

    def test_daily_mission_classification_reads_english(self) -> None:
        zh = next(iter(k for k in ("好运转盘", "摄影达人") if game_text.translations(k)), None)
        if zh is None:
            self.skipTest("no translated daily mission in table")
        en = game_text.translations(zh)[0]
        self.assertEqual(classify_daily_mission(en), classify_daily_mission(zh))


class RedeemMessageTests(unittest.TestCase):
    def test_terminal_and_transient_english_messages(self) -> None:
        from action.claim_tasks import _is_terminal_redeem_message

        self.assertTrue(_is_terminal_redeem_message("Invalid redemption code"))
        self.assertTrue(_is_terminal_redeem_message("Redemption limit reached"))
        self.assertTrue(_is_terminal_redeem_message("Claimed successfully"))
        self.assertFalse(_is_terminal_redeem_message("On cooldown. Please wait."))
        self.assertFalse(_is_terminal_redeem_message("Too many actions. Please try again later."))


if __name__ == "__main__":
    unittest.main()
