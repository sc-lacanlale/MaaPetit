"""Player position (x, y, heading) from MaaPetit's own pose sources. Pure vision, read-only.

Sources, best first:

1. ``task``: a running MaaPetit task that tracks the pose (Island Map Init, Auto Woodcutting)
   publishes it to ``cache/runtime/minimap_state.json``. That pose fuses M-map fixes with
   motion, so it is used while the file is fresh.
2. ``m_map``: the open M map. The orange player arrow gives the heading; the island panorama
   that Island Map Init cached under ``cache/islands/<island_id>/`` turns the arrow into
   island coordinates. Without a cached panorama only the heading and screen point are known.

The world view has no map of the whole island on screen, so a single world-view frame gives no
position. Coordinates are pixels of the cached, north-up island panorama (+x east, +y south);
``heading_deg`` is clockwise from north.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Protocol

import cv2
import numpy as np

from action._woodcutting_io import load_homography
from navigation.island_cache import IslandCacheStore, load_player_name
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from navigation.player_locator import detect_map_player_pose
from navigation.pose_fusion import locate_player_on_pano_detailed

LIVE_MAX_AGE_S = 3.0
MAX_ISLANDS = 4
MIN_MATCH_CONF = 0.38
FRAME = "island_panorama_px"


class PositionProvider(Protocol):
    def live(self) -> dict | None: ...
    def locate(self, frame: np.ndarray | None, *, screen: str | None = None) -> dict: ...


def _deg(value: float) -> float:
    return round(float(value), 1) % 360.0


def _result(available: bool, reason: str = "", **fields) -> dict:
    out = {
        "available": available,
        "x": None,
        "y": None,
        "heading_deg": None,
        "heading_known": False,
        "map": None,
        "frame": None,
        "confidence": 0.0,
        "source": None,
        "reason": reason or None,
    }
    out.update(fields)
    return out


class UnavailablePosition:
    """For servers started without a MaaPetit cache; same result shape as the real provider."""

    def live(self) -> dict | None:
        return None

    def locate(self, frame: np.ndarray | None, *, screen: str | None = None) -> dict:
        return _result(False, "Position tracking is disabled for this server.")


@dataclass
class _Island:
    island_id: str
    mtime: float
    cache: IslandPanoramaCache
    h_rect: np.ndarray
    meta: dict


class MaaPetitPosition:
    """Reads MaaPetit's pose state and cached island panoramas; never writes them."""

    def __init__(self, root: Path, ocr=None, *, live_max_age_s: float = LIVE_MAX_AGE_S, clock=time.time) -> None:
        cache = Path(root) / "cache"
        self.state_path = cache / "runtime" / "minimap_state.json"
        self.store = IslandCacheStore(cache / "islands")
        self.ocr = ocr
        self.live_max_age_s = live_max_age_s
        self.clock = clock
        self._islands: dict[str, _Island] = {}
        self._lock = threading.Lock()

    def live(self) -> dict | None:
        """The pose a running MaaPetit task published, if it is fresh."""
        return self._from_task()

    def locate(self, frame: np.ndarray | None, *, screen: str | None = None) -> dict:
        """``screen`` is the classify_screen result; None skips the check and tries the M map directly."""
        live = self._from_task()
        if live is not None:
            return live
        if frame is None:
            return _result(False, "No frame captured.")
        if screen is not None and screen != "map":
            return _result(False, f"Screen is {screen!r}. Open the M map (or run a MaaPetit task that tracks "
                                  "the pose, such as Auto Woodcutting) to get a position; the world view has "
                                  "no whole-island map to match against.", screen=screen)
        return self._from_map(frame)

    def _from_task(self) -> dict | None:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(state, dict) or not state.get("active"):
            return None
        pose = state.get("pose")
        age = self.clock() - float(state.get("updated_at_ms", 0) or 0) / 1000.0
        if not isinstance(pose, dict) or pose.get("x") is None or age > self.live_max_age_s:
            return None
        known = bool(pose.get("yaw_known", True))
        return _result(
            True,
            x=round(float(pose["x"]), 1),
            y=round(float(pose["y"]), 1),
            heading_deg=_deg(pose.get("yaw_deg") or 0.0) if known else None,
            heading_known=known,
            map=state.get("island_id") or None,
            frame=FRAME,
            confidence=round(float(pose.get("confidence") or 0.0), 3),
            source="task",
            task=state.get("task_name") or None,
            phase=state.get("phase") or None,
            pose_source=pose.get("source") or None,
            sigma_px=pose.get("sigma_xy"),
            age_s=round(age, 2),
        )

    def _from_map(self, frame: np.ndarray) -> dict:
        full = frame if frame.shape[:2] == (720, 1280) else cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        arrow = detect_map_player_pose(full)
        islands = self._load_islands()
        if not islands:
            if arrow is None:
                return _result(False, "No orange player arrow on screen and no cached island panorama. "
                                      "Run Island Map Init in MaaPetit first.")
            return _result(
                False,
                "Heading only: no cached island panorama, so the arrow cannot be placed on the island. "
                "Run Island Map Init in MaaPetit first.",
                heading_deg=_deg(arrow.yaw_deg), heading_known=True, source="m_map_arrow",
                screen_xy=[round(float(v), 1) for v in arrow.foot_xy], panorama={"cached": False},
            )
        self_name = load_player_name(self.store.root) or None
        ocr_fn = self._ocr_fn()
        best = None
        for island in islands:
            det = locate_player_on_pano_detailed(
                island.cache, full, island.h_rect, ocr_fn=ocr_fn, self_name=self_name,
                planet_name=island.meta.get("planet_name"), min_conf=MIN_MATCH_CONF,
            )
            if det is None or det.pano_xy is None:
                continue
            if best is None or det.confidence > best[1].confidence:
                best = (island, det)
        if best is None:
            reason = ("The M map did not match any cached island panorama. Zoom the M map out fully, "
                      "or rebuild the panorama with Island Map Init.")
            extra = {}
            if arrow is not None:
                extra = {"heading_deg": _deg(arrow.yaw_deg), "heading_known": True,
                         "screen_xy": [round(float(v), 1) for v in arrow.foot_xy], "source": "m_map_arrow"}
            return _result(False, reason, panorama={"cached": True, "islands": [i.island_id for i in islands]},
                           **extra)
        island, det = best
        return _result(
            True,
            x=round(float(det.pano_xy[0]), 1),
            y=round(float(det.pano_xy[1]), 1),
            heading_deg=_deg(det.yaw_deg) if det.yaw_known else None,
            heading_known=bool(det.yaw_known),
            map=island.island_id,
            frame=FRAME,
            confidence=round(float(det.confidence), 3),
            source="m_map",
            locator=det.source,
            screen_xy=[round(float(v), 1) for v in det.frame_xy] if det.frame_xy else None,
            ambiguous=bool(det.ambiguous),
            panorama={
                "cached": True,
                "island_id": island.island_id,
                "planet_name": island.meta.get("planet_name"),
                "built_at": island.meta.get("built_at") or island.meta.get("updated_at"),
                "size": [int(island.cache.pano_gray.shape[1]), int(island.cache.pano_gray.shape[0])],
            },
        )

    def _ocr_fn(self):
        if self.ocr is None:
            return None
        ocr = self.ocr

        def call(roi=None, frame=None):
            return ocr(frame, roi)

        return call

    def _load_islands(self) -> list[_Island]:
        """Cached panoramas, newest first, reloaded when Island Map Init rewrites them."""
        found: list[_Island] = []
        with self._lock:
            for island_id in self.store.list_island_ids():
                meta_path = self.store.island_dir(island_id) / "pano_meta.json"
                pano_path = self.store.island_dir(island_id) / "pano_rect.png"
                try:
                    mtime = max(meta_path.stat().st_mtime, pano_path.stat().st_mtime)
                except OSError:
                    continue
                cached = self._islands.get(island_id)
                if cached is None or cached.mtime != mtime:
                    cached = self._read_island(island_id, mtime)
                    if cached is None:
                        self._islands.pop(island_id, None)
                        continue
                    self._islands[island_id] = cached
                found.append(cached)
        found.sort(key=lambda item: item.mtime, reverse=True)
        return found[:MAX_ISLANDS]

    def _read_island(self, island_id: str, mtime: float) -> _Island | None:
        meta = self.store.load_meta(island_id)
        pano = self.store.load_pano(island_id)
        if meta is None or pano is None or pano.size == 0:
            return None
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=float(meta.get("scale", 1.0) or 1.0))
        cache._set_pano_images(pano)
        cache.meta = dict(meta)
        h_rect = load_homography(meta, int(meta.get("tile_w", 1120) or 1120), int(meta.get("tile_h", 398) or 398))
        return _Island(island_id, mtime, cache, h_rect, meta)
