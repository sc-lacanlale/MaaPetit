"""OCR and screen understanding on captured frames, reusing MaaPetit's own detectors."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
import time

import cv2
import numpy as np

from maa.controller import CustomController
from maa.pipeline import JOCR, JRecognitionType
from maa.resource import Resource
from maa.tasker import Tasker
from daily.exploration import DialogueDetector
import game_text
from navigation.beacon_nav import MAP_HEADER_ROI, MAP_TABS_ROI
from quest.marker_vision import MIN_MARKER_SCORE, find_marker_candidates, pick_marker
from quest.npc_names import format_candidates, match_neighbor_lines, name_source, rank_neighbors
from quest.objective import TRACKER_ROI, tracker_from_hits

FULL_ROI = (0, 0, 1280, 720)
DIALOGUE_ROI = (120, 470, 1040, 230)
MAP_HEADER_KEYWORDS = ("区域负荷显示", "区域负荷")
MAP_TAB_KEYWORDS = ("友邻", "设施", "房屋")
WORLD_HINTS = re.compile(r"\b(?:alt\s*show\s*cursor|uid\s*:?\s*\d+)\b", re.IGNORECASE)
LOADING_WORDS = re.compile(r"(?:loading|加载中|载入中|正在加载)", re.IGNORECASE)
SCREEN_CLASSES = ("world", "map", "dialogue", "menu", "loading", "unknown")


@dataclass(frozen=True)
class OcrHit:
    text: str
    box: tuple[int, int, int, int]
    score: float

    def as_dict(self) -> dict:
        return {"text": self.text, "box": list(self.box), "score": round(self.score, 3)}


def clamp_roi(roi, width: int, height: int) -> tuple[int, int, int, int]:
    if roi is None:
        return (0, 0, width, height)
    if len(roi) != 4:
        raise ValueError("roi must be [x, y, w, h].")
    x, y, w, h = (int(v) for v in roi)
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    w = max(1, min(width - x, w))
    h = max(1, min(height - y, h))
    return (x, y, w, h)


def crop(frame: np.ndarray, roi) -> np.ndarray:
    x, y, w, h = clamp_roi(roi, frame.shape[1], frame.shape[0])
    return frame[y:y + h, x:x + w]


def encode_image(frame: np.ndarray, *, roi=None, scale: float = 1.0, fmt: str = "png", quality: int = 85) -> bytes:
    image = crop(frame, roi) if roi is not None else frame
    scale = max(0.05, min(2.0, float(scale)))
    if abs(scale - 1.0) > 1e-3:
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if fmt == "png":
        ok, data = cv2.imencode(".png", image)
    elif fmt in ("jpeg", "jpg"):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, max(10, min(100, int(quality)))])
    else:
        raise ValueError("format must be png or jpeg.")
    if not ok:
        raise RuntimeError("Image encoding failed.")
    return data.tobytes()


def hits_in(hits: list[OcrHit], roi) -> list[OcrHit]:
    x, y, w, h = roi
    found = []
    for hit in hits:
        bx, by, bw, bh = hit.box
        cx, cy = bx + bw / 2, by + bh / 2
        if x <= cx <= x + w and y <= cy <= y + h:
            found.append(hit)
    return found


def joined(hits: list[OcrHit]) -> str:
    return " ".join(hit.text for hit in hits if hit.text)


class _NullController(CustomController):
    """OCR runs on frames we pass in; this controller never touches a window."""

    def connect(self) -> bool:
        return True

    def request_uuid(self) -> str:
        return "maapetit-mcp-observer"

    def start_app(self, intent: str) -> bool:
        return False

    def stop_app(self, intent: str) -> bool:
        return False

    def screencap(self) -> np.ndarray:
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def click(self, x: int, y: int) -> bool:
        return False

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int) -> bool:
        return False

    def touch_down(self, contact: int, x: int, y: int, pressure: int) -> bool:
        return False

    def touch_move(self, contact: int, x: int, y: int, pressure: int) -> bool:
        return False

    def touch_up(self, contact: int) -> bool:
        return False

    def click_key(self, keycode: int) -> bool:
        return False

    def input_text(self, text: str) -> bool:
        return False

    def key_down(self, keycode: int) -> bool:
        return False

    def key_up(self, keycode: int) -> bool:
        return False


class MaaOcr:
    """MaaPetit's OCR model through a separate observer tasker, so OCR never waits on a running task."""

    def __init__(self, resource_dir: Path) -> None:
        self.resource_dir = resource_dir
        self._lock = threading.Lock()
        self._tasker: Tasker | None = None
        self._resource: Resource | None = None
        self._controller: _NullController | None = None

    def _ensure(self) -> Tasker:
        if self._tasker is None:
            resource = Resource()
            if not resource.post_bundle(str(self.resource_dir)).wait().succeeded:
                raise RuntimeError(f"Could not load the MaaPetit resource bundle at {self.resource_dir}.")
            controller = _NullController()
            controller.post_connection().wait()
            tasker = Tasker()
            if not tasker.bind(resource, controller):
                raise RuntimeError("Could not bind the observer tasker.")
            self._resource, self._controller, self._tasker = resource, controller, tasker
        return self._tasker

    def __call__(self, frame: np.ndarray, roi=None) -> list[OcrHit]:
        roi = clamp_roi(roi, frame.shape[1], frame.shape[0])
        with self._lock:
            tasker = self._ensure()
            detail = tasker.post_recognition(JRecognitionType.OCR, JOCR(expected=[".*"], roi=roi), frame).wait().get()
        nodes = getattr(detail, "nodes", None) or []
        recognition = nodes[0].recognition if nodes else None
        results = getattr(recognition, "all_results", None) or []
        hits = []
        for result in results:
            text = (getattr(result, "text", "") or "").strip()
            box = getattr(result, "box", None)
            if not text or box is None:
                continue
            hits.append(OcrHit(text, tuple(int(v) for v in list(box)[:4]), float(getattr(result, "score", 0.0))))
        return hits


def hud_keywords(resource_dir: Path) -> list[re.Pattern[str]]:
    """``MaaPetit_MainDetected``'s expected words: the HUD/phone labels MaaPetit uses to know it is in game."""
    try:
        pipeline = json.loads((resource_dir / "pipeline" / "common.json").read_text(encoding="utf-8-sig"))
        expected = pipeline["MaaPetit_MainDetected"]["expected"]
    except (OSError, ValueError, KeyError, TypeError):
        expected = ["Backpack", "背包"]
    return [re.compile(item, re.IGNORECASE) for item in expected if isinstance(item, str)]


class Vision:
    def __init__(self, ocr, resource_dir: Path) -> None:
        self.ocr = ocr
        self.resource_dir = resource_dir
        self._hud = hud_keywords(resource_dir)
        self._dialogue: DialogueDetector | None = None
        self._dialogue_lock = threading.Lock()

    def dialogue_detector(self) -> DialogueDetector:
        with self._dialogue_lock:
            if self._dialogue is None:
                self._dialogue = DialogueDetector()
            return self._dialogue

    def dialogue(self, frame: np.ndarray) -> dict | None:
        detector = self.dialogue_detector()
        if not getattr(detector, "ready", False):
            return None
        hit = detector.detect(frame)
        if hit is None:
            return None
        return {"kind": hit.kind, "template": hit.template, "box": list(hit.box) if hit.box else None,
                "choices": getattr(hit, "choice_count", 0)}

    def tracker(self, frame: np.ndarray, hits: list[OcrHit] | None = None) -> dict:
        if hits is None:
            hits = self.ocr(frame, TRACKER_ROI)
        else:
            hits = hits_in(hits, TRACKER_ROI)
        tracker = tracker_from_hits(hits)
        objective = tracker.objective
        neighbor = match_neighbor_lines([objective, *tracker.lines]) if objective else None
        return {
            "title": tracker.title,
            "steps": list(tracker.steps),
            "objective": objective,
            "lines": list(tracker.lines),
            "neighbor": neighbor.name if neighbor else None,
            "neighbor_id": neighbor.npc_id if neighbor else None,
            "candidates": format_candidates(rank_neighbors(objective)) if objective else "",
            "name_source": name_source(),
        }

    def marker(self, frame: np.ndarray, min_score: float = MIN_MARKER_SCORE) -> tuple[dict, np.ndarray]:
        candidates, mask = find_marker_candidates(frame)
        best = pick_marker(candidates, frame.shape[1], min_score=min_score)
        result = {
            "found": best is not None,
            "marker": best.as_dict() if best else None,
            "min_score": min_score,
            "candidates": [item.as_dict() for item in candidates[:8]],
        }
        return result, mask

    def classify(self, frame: np.ndarray, hits: list[OcrHit] | None = None) -> dict:
        """world / map / dialogue / menu / loading / unknown, with the evidence used."""
        if hits is None:
            hits = self.ocr(frame, FULL_ROI)
        text = joined(hits)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean, std = float(gray.mean()), float(gray.std())
        evidence: dict = {"mean": round(mean, 1), "std": round(std, 1), "ocr_count": len(hits)}
        if std < 8.0 or LOADING_WORDS.search(text):
            evidence["reason"] = "flat frame" if std < 8.0 else "loading text"
            return {"screen": "loading", "evidence": evidence}
        dialogue = self.dialogue(frame)
        if dialogue is not None:
            evidence["dialogue"] = dialogue
            return {"screen": "dialogue", "evidence": evidence}
        header = joined(hits_in(hits, MAP_HEADER_ROI))
        tabs = joined(hits_in(hits, MAP_TABS_ROI))
        if game_text.text_has_any(header, MAP_HEADER_KEYWORDS) or game_text.text_has_any(tabs, MAP_TAB_KEYWORDS):
            evidence.update(map_header=header, map_tabs=tabs)
            return {"screen": "map", "evidence": evidence}
        hud = sorted({pattern.pattern for pattern in self._hud for hit in hits if pattern.search(hit.text)})
        world_hint = bool(WORLD_HINTS.search(text))
        tracker = hits_in(hits, TRACKER_ROI)
        evidence.update(hud_words=hud, world_hint=world_hint, tracker_text=joined(tracker))
        if world_hint or (hud and tracker):
            return {"screen": "world", "evidence": evidence}
        if hud or len(hits) >= 3:
            return {"screen": "menu", "evidence": evidence}
        return {"screen": "unknown", "evidence": evidence}

    def analyze(self, frame: np.ndarray) -> dict:
        """One full-frame OCR pass shared by the classifier, tracker, and dialogue reader."""
        started = time.perf_counter()
        hits = self.ocr(frame, FULL_ROI)
        screen = self.classify(frame, hits)
        tracker = self.tracker(frame, hits)
        dialogue_text = joined(hits_in(hits, DIALOGUE_ROI)) if screen["screen"] == "dialogue" else ""
        marker, _ = self.marker(frame)
        return {
            "screen": screen["screen"],
            "screen_evidence": screen["evidence"],
            "tracker": tracker,
            "dialogue_text": dialogue_text,
            "marker": marker["marker"],
            "marker_found": marker["found"],
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }
