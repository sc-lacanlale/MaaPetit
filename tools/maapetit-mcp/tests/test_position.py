"""get_position: task pose file, M-map arrow on a cached panorama, and the world-view refusal."""
from __future__ import annotations

import json
import shutil
import time
import unittest

from _support import FakeOcr, make_app, make_root

import cv2
import numpy as np

from navigation.island_cache import IslandCacheStore
from navigation.map_panorama import PANO_SCHEMA_VERSION
from navigation.player_locator import detect_map_player_pose

from maapetit_mcp.position import MaaPetitPosition
from test_tools import call, payload

MAP_OCR = [("Area Load Display", (950, 30, 180, 30), 0.99), ("Neighbors", (80, 530, 90, 30), 0.99)]
VIEWPORT = (90, 72, 1120, 398)


def textured_world(w: int = 2000, h: int = 1000, seed: int = 136) -> np.ndarray:
    rng = np.random.default_rng(seed)
    world = cv2.GaussianBlur(rng.integers(85, 215, size=(h, w, 3), dtype=np.uint8), (5, 5), 1.0)
    for y in range(45, h - 45, 68):
        for x in range(45, w - 45, 84):
            col = (int(rng.integers(40, 220)), int(rng.integers(45, 220)), int(rng.integers(30, 190)))
            kind = ((x // 84) + (y // 68)) % 3
            if kind == 0:
                cv2.rectangle(world, (x, y), (x + 28, y + 22), col, -1)
            elif kind == 1:
                cv2.circle(world, (x + 14, y + 12), 14, col, -1)
            else:
                cv2.fillConvexPoly(world, np.array([[x, y + 22], [x + 16, y], [x + 30, y + 20]], np.int32), col)
    return world


def map_frame(world: np.ndarray, left: int, top: int, *, arrow: bool = True) -> np.ndarray:
    vx, vy, vw, vh = VIEWPORT
    frame = np.full((720, 1280, 3), (58, 62, 65), np.uint8)
    frame[vy:vy + vh, vx:vx + vw] = world[top:top + vh, left:left + vw]
    if arrow:
        cv2.fillConvexPoly(frame, np.array([[640, 240], [622, 260], [658, 260]], np.int32), (118, 175, 255))
    return frame


def name_hit(frame: np.ndarray, name: str = "Nova42") -> tuple:
    """The nickname OCR would read above the arrow; the locator needs it to accept the arrow."""
    x, y, w, h = detect_map_player_pose(frame).name_roi
    return (name, (x + w // 4, y + h // 4, w // 2, h // 2), 0.95)


def cache_island(root, world: np.ndarray, island_id: str = "home_test0001") -> None:
    store = IslandCacheStore(root / "cache" / "islands")
    h, w = world.shape[:2]
    store.save_pano(island_id, world)
    store.save_meta(island_id, {
        "version": PANO_SCHEMA_VERSION, "island_id": island_id, "planet_name": "home", "scale": 1.0,
        "viewport_roi": list(VIEWPORT), "tile_w": VIEWPORT[2], "tile_h": VIEWPORT[3],
        "canvas_w": w, "canvas_h": h, "west_x": 0.0, "east_x": float(w), "north_y": 0.0, "south_y": float(h),
        "H_rect": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "built_at": "2026-12-01T10:00:00",
    })


def write_task_state(root, *, age_s: float = 0.0, active: bool = True) -> None:
    path = root / "cache" / "runtime" / "minimap_state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": 1, "updated_at_ms": int((time.time() - age_s) * 1000), "active": active,
        "task_name": "auto_woodcutting", "phase": "navigate", "island_id": "home_test0001",
        "pose": {"x": 812.4, "y": 433.9, "yaw_deg": 271.5, "sigma_xy": 6.0, "sigma_yaw": 3.0,
                 "confidence": 0.82, "source": "fused", "yaw_known": True},
    }), encoding="utf-8")


class PositionProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = make_root()
        self.provider = MaaPetitPosition(self.root, ocr=FakeOcr([]))

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_fresh_task_pose_wins(self) -> None:
        write_task_state(self.root)
        data = self.provider.locate(None, screen="world")
        self.assertTrue(data["available"])
        self.assertEqual(data["source"], "task")
        self.assertEqual((data["x"], data["y"], data["heading_deg"]), (812.4, 433.9, 271.5))
        self.assertEqual(data["map"], "home_test0001")
        self.assertEqual(data["frame"], "island_panorama_px")

    def test_stale_or_inactive_task_pose_is_ignored(self) -> None:
        write_task_state(self.root, age_s=30.0)
        self.assertIsNone(self.provider.live())
        write_task_state(self.root, active=False)
        self.assertIsNone(self.provider.live())

    def test_world_view_has_no_position(self) -> None:
        data = self.provider.locate(np.zeros((720, 1280, 3), np.uint8), screen="world")
        self.assertFalse(data["available"])
        self.assertIn("M map", data["reason"])

    def test_arrow_without_cached_panorama_gives_heading_only(self) -> None:
        data = self.provider.locate(map_frame(textured_world(), 400, 300), screen="map")
        self.assertFalse(data["available"])
        self.assertFalse(data["panorama"]["cached"])
        self.assertIsNotNone(data["heading_deg"])
        self.assertIn("Island Map Init", data["reason"])

    def test_m_map_arrow_on_cached_panorama(self) -> None:
        world = textured_world()
        cache_island(self.root, world)
        left, top = 400, 300
        frame = map_frame(world, left, top)
        self.provider.ocr = FakeOcr([name_hit(frame)])
        data = self.provider.locate(frame, screen="map")
        self.assertTrue(data["available"], data)
        self.assertEqual(data["source"], "m_map")
        self.assertEqual(data["map"], "home_test0001")
        self.assertTrue(data["panorama"]["cached"])
        sx, sy = data["screen_xy"]
        self.assertAlmostEqual(data["x"], left + sx - VIEWPORT[0], delta=6.0)
        self.assertAlmostEqual(data["y"], top + sy - VIEWPORT[1], delta=6.0)
        self.assertTrue(data["heading_known"])
        self.assertLess(data["heading_deg"], 360.0)
        self.assertLessEqual(abs(((data["heading_deg"] + 180.0) % 360.0) - 180.0), 6.0)

    def test_unmatched_map_reports_cached_islands(self) -> None:
        cache_island(self.root, textured_world(seed=1))
        data = self.provider.locate(map_frame(textured_world(seed=99), 400, 300), screen="map")
        self.assertFalse(data["available"])
        self.assertEqual(data["panorama"]["islands"], ["home_test0001"])


class PositionToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = make_root()

    def tearDown(self) -> None:
        self.app.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def test_get_position_on_open_map(self) -> None:
        world = textured_world()
        cache_island(self.root, world)
        frame = map_frame(world, 500, 200)
        self.app, server, _ = make_app(self.root, frames=[frame], ocr=FakeOcr([*MAP_OCR, name_hit(frame)]))
        data = payload(call(server, "get_position"))
        self.assertTrue(data["available"], data)
        self.assertEqual(data["source"], "m_map")
        state = payload(call(server, "get_state"))
        self.assertEqual(state["screen"], "map")
        self.assertTrue(state["position"]["available"])

    def test_get_position_uses_task_pose(self) -> None:
        write_task_state(self.root)
        self.app, server, _ = make_app(self.root)
        data = payload(call(server, "get_position"))
        self.assertEqual(data["source"], "task")


if __name__ == "__main__":
    unittest.main()
