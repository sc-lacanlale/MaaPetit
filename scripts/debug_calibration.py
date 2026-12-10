"""岛屿三档移速与大角度转镜独立调试校准脚本。

用法示例：
  # 离线模拟：在已有岛屿缓存上核验无障碍宽走廊、最近开阔平地迁址与 calibration.json 清洗
  python scripts/debug_calibration.py --cache-root cache/islands --simulate-corridor
  python scripts/debug_calibration.py --cache-root E:\\MaaPetit\\textapp\\cache\\islands --island-id 星海星_d46464a8 --simulate-corridor --start-x 1120 --start-y 820

  # 实机调试：直连游戏窗口执行三档移速 + 大角度转镜开图校准（默认 --dry-run 不落盘，加 --apply 写回）
  python scripts/debug_calibration.py --dry-run
  python scripts/debug_calibration.py --apply --walk-sec 1.4 --sprint-sec 1.2 --slow-sec 1.2 --turn-dx 360
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from navigation.island_cache import IslandCacheStore
from navigation.motion_calibration import (
    find_nearest_calibration_spot,
    find_open_calibration_corridor,
    plan_flat_calibration_path,
    sanitize_calibration_dict,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _resolve_island_id(store: IslandCacheStore, requested: str) -> str:
    if requested:
        return requested
    if not store.root.is_dir():
        raise FileNotFoundError(f"缓存目录不存在：{store.root}")
    candidates: list[tuple[float, str]] = []
    for entry in store.root.iterdir():
        if entry.is_dir() and (entry / "grid.npz").is_file():
            mtime = (entry / "grid.npz").stat().st_mtime
            candidates.append((mtime, entry.name))
    if not candidates:
        raise FileNotFoundError(f"在 {store.root} 下未找到任何包含 grid.npz 的岛屿缓存。")
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _run_simulate_corridor(args: argparse.Namespace) -> int:
    store = IslandCacheStore(args.cache_root)
    island_id = _resolve_island_id(store, args.island_id)
    grid = store.load_grid(island_id)
    objs = store.load_objects(island_id)
    meta = store.load_meta(island_id) or {}
    raw_cal = store.load_calibration(island_id)
    clean_cal = sanitize_calibration_dict(raw_cal)
    if grid is None:
        print(f"[error] 无法加载 {island_id}/grid.npz")
        return 2

    avoid_pts: list[tuple[float, float]] = []
    trees = []
    if objs is not None:
        trees = [t for t in objs.trees if not t.removed]
        avoid_pts.extend((t.x, t.y) for t in trees)
        avoid_pts.extend((b.x, b.y) for b in objs.buildings)

    print(f"=== 离线宽走廊校准模拟：{island_id} ({meta.get('planet_name', island_id)}) ===")
    print(f"grid={grid.shape[1]}x{grid.shape[0]} (res={grid.resolution_px}px), pano={grid.pano_w}x{grid.pano_h}, avoid_pts={len(avoid_pts)}")
    print(
        f"raw_cal:   walk={raw_cal.get('v_walk_px_s')} sprint={raw_cal.get('v_sprint_px_s')} "
        f"slow={raw_cal.get('v_slow_walk_px_s')} dpp={raw_cal.get('deg_per_mouse_px')}"
    )
    print(
        f"clean_cal: walk={clean_cal['v_walk_px_s']} sprint={clean_cal['v_sprint_px_s']} "
        f"slow={clean_cal['v_slow_walk_px_s']} dpp={clean_cal['deg_per_mouse_px']}"
    )

    test_points: list[tuple[str, tuple[float, float]]] = []
    if args.start_x is not None and args.start_y is not None:
        test_points.append(("user_start", (float(args.start_x), float(args.start_y))))
    else:
        test_points.append(("pano_center", (grid.pano_w * 0.5, grid.pano_h * 0.5)))
        if trees:
            t0 = trees[0]
            test_points.append((f"near_{t0.id}", (t0.approach_x, t0.approach_y)))
            t_mid = trees[len(trees) // 2]
            test_points.append((f"near_{t_mid.id}", (t_mid.approach_x, t_mid.approach_y)))

    any_spot = False
    for label, pt in test_points:
        direct = find_open_calibration_corridor(
            grid, pt, min_dist_px=args.min_corridor, clearance_cells=args.clearance, avoid_points=avoid_pts,
        )
        spot = find_nearest_calibration_spot(
            grid, pt, min_corridor_px=args.min_corridor, clearance_cells=args.clearance, avoid_points=avoid_pts,
        )
        print(f"\n[{label}] start=({pt[0]:.1f}, {pt[1]:.1f})")
        print(f"  原地宽走廊(>={args.min_corridor:.0f}px, ±{args.clearance}格): {direct}")
        if spot is None:
            print("  最近开阔平地: None")
        else:
            any_spot = True
            sxy, syaw, sdist = spot
            path = plan_flat_calibration_path(grid, pt, sxy)
            print(
                f"  最近开阔平地: spot=({sxy[0]:.1f}, {sxy[1]:.1f}), yaw={syaw:.1f}°, "
                f"corridor={sdist:.1f}px, flat_path_reachable={path.reachable}, wps={len(path.waypoints)}"
            )
    return 0 if any_spot else 1


class _LiveCliRuntime:
    """轻量直连实机运行封装，供 `debug_calibration.py` 复用 `run_calibrate_motion`。"""

    def __init__(self, controller: Any) -> None:
        self.controller = controller
        self.stopped = False
        self.game_keys = None

    def capture(self):
        return self.controller.post_screencap().wait().get()

    def sleep(self, sec: float) -> None:
        if float(sec) > 0.0:
            time.sleep(float(sec))

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> None:
        self.controller.post_click(int(x), int(y)).wait()
        self.sleep(post_delay)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, *, duration: int = 350, post_delay: float = 0.0) -> None:
        self.controller.post_swipe(int(x1), int(y1), int(x2), int(y2), int(duration)).wait()
        self.sleep(post_delay)

    def log(self, msg: str, *, detail: bool = False) -> None:
        del detail
        print(msg, flush=True)


def _run_live(args: argparse.Namespace) -> int:
    maafw_dir = ROOT / "maafw"
    if maafw_dir.is_dir() and not os.environ.get("MAAFW_BINARY_PATH"):
        os.environ["MAAFW_BINARY_PATH"] = str(maafw_dir)
    from maa.controller import Win32Controller
    from maa.toolkit import Toolkit
    from action.motion_calibrate_action import run_calibrate_motion

    Toolkit.init_option(str(ROOT))
    windows = Toolkit.find_desktop_windows()
    target = next((w for w in windows if "星布谷地" in (w.window_name or "") or "Petit" in (w.window_name or "")), None)
    if target is None:
        print("[error] 未找到运行中的《星布谷地》游戏窗口；离线排查请加 --simulate-corridor。")
        return 2
    ctrl = Win32Controller(target.hwnd)
    if not ctrl.post_connection().wait().succeeded:
        print(f"[error] 连接游戏窗口失败 (hwnd={target.hwnd})。")
        return 2
    rt = _LiveCliRuntime(ctrl)
    dry_run = bool(args.dry_run or not args.apply)
    res = run_calibrate_motion(
        rt, cache_root=args.cache_root, island_id=args.island_id,
        allow_relocate=not args.no_relocate, walk_sec=args.walk_sec, sprint_sec=args.sprint_sec,
        slow_sec=args.slow_sec, turn_mouse_dx=args.turn_dx, turn_walk_sec=args.turn_walk_sec, dry_run=dry_run,
    )
    print("\n=== 校准摘要 JSON ===")
    print(json.dumps(res.calibration or {}, ensure_ascii=False, indent=2))
    return 0 if res.succeeded else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="岛屿三档移速与大角度转镜独立调试校准工具")
    p.add_argument("--cache-root", type=str, default=str(ROOT / "cache" / "islands"), help="岛屿缓存根目录")
    p.add_argument("--island-id", type=str, default="", help="目标岛屿 ID（省略则自动匹配或取最新缓存）")
    p.add_argument("--simulate-corridor", action="store_true", help="离线模拟：在已有缓存上验证宽走廊与最近开阔平地")
    p.add_argument("--start-x", type=float, default=None, help="离线模拟自定义起点 X")
    p.add_argument("--start-y", type=float, default=None, help="离线模拟自定义起点 Y")
    p.add_argument("--min-corridor", type=float, default=110.0, help="最小宽走廊长度（px）")
    p.add_argument("--clearance", type=int, default=2, help="射线左右安全余量格数")
    p.add_argument("--dry-run", action="store_true", help="试跑校准但不写回 calibration.json")
    p.add_argument("--apply", action="store_true", help="实机校准完成后写回 calibration.json")
    p.add_argument("--walk-sec", type=float, default=1.4, help="正常走实测时长（秒）")
    p.add_argument("--sprint-sec", type=float, default=1.2, help="冲刺实测时长（秒）")
    p.add_argument("--slow-sec", type=float, default=1.2, help="慢走实测时长（秒）")
    p.add_argument("--turn-dx", type=int, default=360, help="大角度转镜鼠标水平增量（px）")
    p.add_argument("--turn-walk-sec", type=float, default=0.8, help="转镜后验证直走时长（秒）")
    p.add_argument("--no-relocate", action="store_true", help="禁用原地走廊不足时的纯平自动迁址")
    return p


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_parser().parse_args(argv)
    if args.simulate_corridor:
        return _run_simulate_corridor(args)
    return _run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
