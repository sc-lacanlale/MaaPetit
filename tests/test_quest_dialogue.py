"""Auto Quest reads conversations through: advance lines, answer choices, never stop on one."""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()

import quest.dialogue as dialogue_mod  # noqa: E402
from quest.dialogue import DialogueIO, choice_order, read_through  # noqa: E402
from quest.npc_names import match_neighbor, rank_neighbors  # noqa: E402
from quest.objective import clean_tracker_line, split_glued_words, tracking_target  # noqa: E402

_BOXES = ((900, 200, 300, 50), (900, 270, 300, 50))


class _Talk:
    """Scripted conversation. ``script`` is a list of (kind, seconds) frames shown in order;
    a choice frame stays until picked, and ``after_pick`` decides what follows."""

    def __init__(self, script, *, texts=("Sure!", "Not now."), pill_until=0.0, after_pick=None):
        self.script = list(script)
        self.texts = texts
        self.pill_until = pill_until
        self.after_pick = after_pick or (lambda talk, index: [])
        self.now = 0.0
        self.started = 0.0
        self.advances = 0
        self.picked: list[int] = []
        self.logs: list[str] = []
        self.stopped = False
        self.stop_after_advances = None

    def capture(self):
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def log(self, text: str, **_kwargs) -> None:
        self.logs.append(text)

    def current(self) -> str:
        while self.script:
            kind, seconds = self.script[0]
            if kind == "choice" or self.now - self.started < seconds:
                return kind
            self.script.pop(0)
            self.started = self.now
        return ""

    def io(self) -> DialogueIO:
        def advance():
            self.advances += 1
            if self.stop_after_advances is not None and self.advances >= self.stop_after_advances:
                self.stopped = True

        def pick(box):
            index = _BOXES.index(box)
            self.picked.append(index)
            self.script.pop(0)
            self.script[:0] = self.after_pick(self, index)
            self.started = self.now

        return DialogueIO(
            kind=lambda _frame: self.current(),
            choices=lambda _frame: _BOXES if self.current() == "choice" else (),
            interact_prompt=lambda _frame: self.now < self.pill_until,
            choice_texts=lambda _frame, boxes: self.texts[: len(boxes)],
            advance=advance,
            pick=pick,
            is_menu_item=lambda text: text in {"Chat", "Gift"},
        )


class ReadThroughTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"PI_CLIENT_LANGUAGE": "en_us"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, talk: _Talk, seconds: float = 120.0):
        clock = SimpleNamespace(monotonic=lambda: talk.now)
        with mock.patch.object(dialogue_mod, "wall_time", clock):
            return read_through(talk, talk.io(), deadline=seconds, label="Mobai")

    def test_plain_dialogue_is_advanced_until_it_closes(self) -> None:
        """The live case: teardrop arrow, no choices. Advance it, never stop."""
        talk = _Talk([("teardrop", 2.0), ("typing", 1.0), ("teardrop", 1.0)])
        result = self._run(talk)
        self.assertEqual(result.status, "closed")
        self.assertGreater(result.advances, 3)
        self.assertEqual(result.picks, 0)
        self.assertTrue(any("Conversation with Mobai finished" in line for line in talk.logs))

    def test_one_frame_choice_misdetect_is_ignored(self) -> None:
        reads = iter(["teardrop", "choice", "teardrop", "choice", "choice", "teardrop"])
        talk = _Talk([])
        io = talk.io()
        io.kind = lambda _frame: next(reads, "")
        clock = SimpleNamespace(monotonic=lambda: talk.now)
        with mock.patch.object(dialogue_mod, "wall_time", clock):
            result = read_through(talk, io, deadline=60.0)
        self.assertEqual(result.status, "closed")
        self.assertEqual((talk.picked, result.picks), ([], 0))
        self.assertGreater(result.advances, 0)

    def test_lingering_interact_pill_is_not_a_choice(self) -> None:
        """The [F] Mobai pill looks like a charcoal choice pill while the bubble opens."""
        talk = _Talk([("choice", 0.0)], pill_until=1e9)
        result = self._run(talk, seconds=10.0)
        self.assertEqual(talk.picked, [])
        self.assertEqual(result.advances, 0)
        self.assertEqual(result.status, "timeout")

    def test_real_choice_is_picked_after_debounce(self) -> None:
        talk = _Talk([("teardrop", 0.5), ("choice", 0.0)], after_pick=lambda t, i: [("teardrop", 0.5)])
        result = self._run(talk)
        self.assertEqual(result.status, "closed")
        self.assertEqual(talk.picked, [0])
        self.assertTrue(any('picking option 1/2 "Sure!"' in line for line in talk.logs))

    def test_choices_are_picked_regardless_of_assist_settings(self) -> None:
        """Nothing about the assist options reaches read_through: it always answers."""
        talk = _Talk([("choice", 0.0)], after_pick=lambda t, i: [])
        self.assertEqual(self._run(talk).status, "closed")
        self.assertEqual(talk.picked, [0])

    def test_story_answer_beats_neighbor_menu_items(self) -> None:
        talk = _Talk([("choice", 0.0)], texts=("Chat", "About the dinner..."))
        self._run(talk)
        self.assertEqual(talk.picked, [1])

    def test_same_menu_after_picks_rotates_to_the_next_option(self) -> None:
        def again(t, index):
            return [("choice", 0.0)] if index == 0 else []

        talk = _Talk([("choice", 0.0)], after_pick=again)
        result = self._run(talk)
        self.assertEqual(result.status, "closed")
        self.assertEqual(talk.picked, [0, 0, 1])
        self.assertTrue(any("still showing after 2 pick(s); trying option 2" in line for line in talk.logs))

    def test_waiting_bubble_is_not_advanced(self) -> None:
        talk = _Talk([("waiting", 2.0)])
        result = self._run(talk)
        self.assertEqual((result.status, result.advances), ("closed", 0))

    def test_stop_request_ends_the_read(self) -> None:
        talk = _Talk([("teardrop", 30.0)])
        talk.stop_after_advances = 2
        self.assertEqual(self._run(talk).status, "stopped")

    def test_choice_order(self) -> None:
        menu = {"Chat", "Gift"}.__contains__
        self.assertEqual(choice_order(("Chat", "Yes", "Gift", "No"), 4, menu), [1, 3, 0, 2])
        self.assertEqual(choice_order((), 2, menu), [0, 1])


class GluedWordTests(unittest.TestCase):
    def test_missing_space_before_a_name(self) -> None:
        self.assertEqual(split_glued_words("Searching forMobai"), "Searching for Mobai")
        self.assertEqual(clean_tracker_line("Talk toNoelle"), "Talk to Noelle")
        self.assertEqual(tracking_target("Searching forMobai"), "Mobai")

    def test_glued_name_is_an_exact_match(self) -> None:
        if match_neighbor("Mobai") is None:
            self.skipTest("neighbor name table is not available")
        top = rank_neighbors("Searching forMobai", limit=1)[0]
        self.assertEqual((top.name, top.score, top.how), ("Mobai", 1.0, "exact"))
        self.assertEqual(match_neighbor("Talk toMobai").name, "Mobai")

    def test_ordinary_words_are_untouched(self) -> None:
        self.assertEqual(split_glued_words("First-Day Dinner"), "First-Day Dinner")
        self.assertEqual(split_glued_words("Searching for Mobai"), "Searching for Mobai")


if __name__ == "__main__":
    unittest.main()
