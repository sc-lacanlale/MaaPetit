"""地图源 B 探针：只读枚举并解析星布谷地本地 BTID/NVDB 缓存。

默认只读：不复制快照、不创建输出目录、不写入游戏缓存。用法示例：

    E:\\MaaPetit\\python\\python.exe tools/game_cache_probe.py --list
    E:\\MaaPetit\\python\\python.exe tools/game_cache_probe.py --scene 2 --map-id 10000040
    E:\\MaaPetit\\python\\python.exe tools/game_cache_probe.py --scene 2 --json

不带任何过滤条件时只做快速枚举（等价 ``--list``），避免默认解析上万多边形；
给出 ``--uid/--scene/--map-id`` 后再完整解析并打印图层单元格数与栅格覆盖率。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from navigation.game_cache import (  # noqa: E402
    GameCacheFormatError,
    GameCacheSet,
    default_game_cache_root,
    discover_game_cache,
)

MISSING_HINT = (
    "请先启动游戏并进入自己星球加载一次地图，"
    "或用 --root 指定包含 Navmesh/BlockTerrainInfo 的缓存根目录。"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="只读解析星布谷地本地 BTID/NVDB 缓存并统计世界栅格覆盖率。",
        epilog="无过滤条件时仅枚举；指定 --uid/--scene/--map-id 后完整解析。",
    )
    parser.add_argument("--root", default=None, help="缓存根目录（默认 %%USERPROFILE%%/AppData/LocalLow/miHoYo/星布谷地）")
    parser.add_argument("--list", action="store_true", help="只枚举缓存集，不解析二进制")
    parser.add_argument("--uid", default=None, help="只处理指定 UID")
    parser.add_argument("--scene", type=int, default=None, help="只处理指定 scene")
    parser.add_argument("--map-id", type=int, default=None, help="只处理指定 map_id")
    parser.add_argument("--surface", type=int, default=0, help="NVDB surface 索引（默认 0）")
    parser.add_argument("--samples", type=int, default=1, help="每格子采样边长（默认 1，越大越慢）")
    parser.add_argument("--limit", type=int, default=None, help="最多完整解析多少个缓存集")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    return parser


def _format_bytes(value: int) -> str:
    if value >= 1024 * 1024:
        return f"{value / (1024 * 1024):.2f} MiB"
    if value >= 1024:
        return f"{value / 1024:.1f} KiB"
    return f"{value} B"


def _has_filter(args: argparse.Namespace) -> bool:
    return args.uid is not None or args.scene is not None or args.map_id is not None


def _select(sets: Sequence[GameCacheSet], args: argparse.Namespace) -> list[GameCacheSet]:
    selected: list[GameCacheSet] = []
    for entry in sets:
        if args.uid is not None and entry.uid != str(args.uid):
            continue
        if args.scene is not None and entry.scene != args.scene:
            continue
        if args.map_id is not None and entry.map_id != args.map_id:
            continue
        selected.append(entry)
    return selected


def _print_list(sets: Sequence[GameCacheSet], root: Path) -> None:
    print(f"缓存根: {root}")
    if not sets:
        print("未发现任何缓存集。")
        print(MISSING_HINT)
        return
    nav_count = sum(1 for item in sets if item.nav_path is not None)
    print(f"发现 {len(sets)} 个缓存集（有 navmesh: {nav_count}）")
    for index, entry in enumerate(sets, 1):
        summary = entry.summarize()
        layers = ", ".join(layer["name"] for layer in summary["layers"]) or "-"
        nav_state = "yes" if summary["has_navmesh"] else "no"
        print(
            f"[{index}] uid={entry.uid} {entry.prefix} nav={nav_state} "
            f"layers={summary['layer_count']} btid={_format_bytes(summary['btid_bytes'])}"
        )
        print(f"      layers: {layers}")


def _analyze(entry: GameCacheSet, args: argparse.Namespace) -> dict[str, Any]:
    summary = entry.summarize()
    if entry.nav_path is None:
        raise GameCacheFormatError(f"缓存集 {entry.prefix} 没有 navmesh（仅有 BTID 图层）")
    world = entry.to_world_grid(surface=args.surface, samples=args.samples)
    return {
        "set": summary,
        "world": world.summarize(),
    }


def _print_analysis(result: dict[str, Any], args: argparse.Namespace) -> None:
    summary = result["set"]
    world = result["world"]
    print(f"\n=== uid={summary['uid']} {summary['prefix']} ===")
    nav_path = summary["nav_path"] or "-"
    print(f"navmesh: {nav_path} ({_format_bytes(summary['nav_bytes'])})")
    print(f"BTID: {summary['layer_count']} 层, {_format_bytes(summary['btid_bytes'])}")
    for name, layer in world["layers"].items():
        print(
            f"  {name}: cells={layer['cells']} in_grid={layer['in_grid']} "
            f"coverage={layer['coverage']:.6f}"
        )
    nav = world["nav"]
    print(f"导航多边形: {world['polygons']} (surface={args.surface})")
    heights = (
        f"[{nav['height_min']}, {nav['height_max']}]"
        if nav["height_min"] is not None
        else "无"
    )
    print(
        f"栅格: samples={nav['samples']} covered={nav['covered_cells']}/{nav['cells']} "
        f"coverage={nav['coverage']:.6f} height={heights}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    # 便携版 Python 在 Windows 默认 cp936，而 PowerShell 7 按 UTF-8 解码；
    # 统一输出为 UTF-8，避免中文缓存路径与图层提示变成乱码。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass
    args = build_parser().parse_args(argv)
    root = default_game_cache_root() if args.root is None else Path(args.root).expanduser()
    if not root.is_dir():
        print(f"未找到星布谷地本地缓存目录: {root}", file=sys.stderr)
        print(MISSING_HINT, file=sys.stderr)
        if args.json:
            print(
                json.dumps(
                    {"root": str(root), "found": False, "sets": [], "message": MISSING_HINT},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return 0

    sets = discover_game_cache(root)
    selected = _select(sets, args)
    if args.list or not _has_filter(args):
        if args.json:
            print(
                json.dumps(
                    {
                        "root": str(root),
                        "found": bool(sets),
                        "sets": [entry.summarize() for entry in selected],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            _print_list(selected, root)
            if selected and not args.list:
                print("\n提示: 加 --scene/--map-id/--uid 可完整解析导航多边形与栅格覆盖率。")
        return 0

    if not selected:
        message = f"没有匹配的缓存集: uid={args.uid} scene={args.scene} map_id={args.map_id}"
        if args.json:
            print(
                json.dumps(
                    {
                        "root": str(root),
                        "found": bool(sets),
                        "sets": [],
                        "analyses": [],
                        "message": message,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(message)
            _print_list(sets, root)
        return 1

    if args.limit is not None:
        selected = selected[: max(0, args.limit)]
    analyses: list[dict[str, Any]] = []
    failures = 0
    for entry in selected:
        try:
            result = _analyze(entry, args)
        except (GameCacheFormatError, OSError, ValueError) as exc:
            failures += 1
            if args.json:
                analyses.append({"set": entry.summarize(), "error": str(exc)})
            else:
                print(f"\n=== uid={entry.uid} {entry.prefix} ===")
                print(f"解析失败: {exc}", file=sys.stderr)
            continue
        analyses.append(result)
        if not args.json:
            _print_analysis(result, args)

    if args.json:
        print(
            json.dumps(
                {
                    "root": str(root),
                    "found": True,
                    "sets": [entry.summarize() for entry in selected],
                    "analyses": analyses,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
