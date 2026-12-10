"""WASD 平移的平面 M 图采集与行式拼接（A 的自动扫描实现）。

原项目 BetterPetitPlanet 的扫描器不用鼠标拖拽，而是在 M 图里按住 W/A/S/D
平移、固定倍数放大，并用行式全局配准 + 接缝合成。鼠标拖拽会受地图惯性、
鼠标加速和落点误差影响，逐块累积后就是黑边和重影；这里按原项目的方向键
路径实现，位移由按住时长控制，步长稳定得多。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from navigation.bundle_stitcher import extract_features, match_overlap, stitch_serpentine_rows

_PAN_KEY = {"left": "left", "right": "right", "up": "forward", "down": "backward"}
# 拼接失败原因：下一步上报到任务日志，否则只剩一句「拼图失败」无从排查。
LAST_STITCH_ERROR: list[str] = [""]
_REGION_TOGGLE = (0.892, 0.056)
_ZOOM_PLUS = (0.036, 0.312)
_SAFE_CROP = (0.08, 0.12, 0.92, 0.68)


def _capture(runtime: Any) -> np.ndarray | None:
    frame = runtime.capture() if callable(getattr(runtime, "capture", None)) else None
    return frame if isinstance(frame, np.ndarray) and frame.size else None


def _crop(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _SAFE_CROP
    return frame[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)].copy()


def _unchanged(a: np.ndarray | None, b: np.ndarray | None, thresh: float = 2.0) -> bool:
    """两帧是否「停滞」（对齐 BPP `MapUiInspector.IsStalled`）。

    先缩到 1/8 用 Area 插值压掉雪花/海浪等稀疏噪声；全通道均值 `> thresh+1` 直接判
    「在动」，否则再看 P75 是否 `<= thresh`。只看均值会被大块静止区域的亮度漂移骗过去。
    """
    if a is None or b is None or a.shape != b.shape:
        return False
    sw, sh = max(1, a.shape[1] // 8), max(1, a.shape[0] // 8)
    small_a = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA)
    delta = cv2.absdiff(small_a, small_b)
    if float(delta.mean()) > thresh + 1.0:
        return False
    return float(np.percentile(delta, 75.0)) <= thresh


def _click_norm(runtime: Any, x: float, y: float) -> bool:
    frame = _capture(runtime)
    if frame is None:
        return False
    h, w = frame.shape[:2]
    click = getattr(runtime, "click", None)
    if not callable(click):
        return False
    return bool(click(int(round(x * w)), int(round(y * h)), post_delay=0.18))


def _region_grid_on(frame: np.ndarray) -> bool:
    h, w = frame.shape[:2]
    roi = frame[int(0.032 * h):int(0.080 * h), int(0.865 * w):int(0.922 * w)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (15, 100, 150), (35, 255, 255))
    return cv2.countNonZero(mask) / float(mask.size) >= 0.22


def prepare_map(runtime: Any, *, zoom_clicks: int = 8) -> bool:
    """确认区域加载网格开启，并放大到原项目使用的固定倍率。

    区域网格必须开着：绿色 16×16 网格线是检测 chunk 晶格、把曲面拼接拉正成精确正方形的唯一依据。
    关掉后 chunk 检测无从下手，米制尺度只能靠猜。
    """
    frame = _capture(runtime)
    if frame is None:
        return False
    if not _region_grid_on(frame):
        _click_norm(runtime, *_REGION_TOGGLE)
        # numpy 数组不能直接参与 `or`（多元素布尔歧义）；只在重拍成功时替换。
        retry = _capture(runtime)
        if retry is not None:
            frame = retry
    for _ in range(max(0, int(zoom_clicks))):
        _click_norm(runtime, *_ZOOM_PLUS)
    return _capture(runtime) is not None


def _hold(runtime: Any, key: str, seconds: float, settle: float) -> np.ndarray | None:
    hold = getattr(runtime, "hold_key", None)
    if not callable(hold):
        return None
    hold(_PAN_KEY[key], float(seconds))
    sleep = getattr(runtime, "sleep", None)
    if callable(sleep):
        sleep(float(settle))
    return _capture(runtime)


def _measure_pan(a: np.ndarray, b: np.ndarray, axis: int, expected: float) -> float:
    """测 b 相对 a 沿 axis 的位移（0 水平 / 1 垂直），失败返回 0。

    复用拼接器的特征与匹配：这里的目的是「知道这一下到底走了多远」，
    不是精确配准，所以给一个围绕预期值的窄搜索窗即可。
    """
    if abs(expected) < 8.0:
        return 0.0
    # 窗必须窄。roi 的高度是 h - 2*pad - maxY，而 patchH = min(h/3, (y2-y1)/2)：
    # 窗开到 247 时 patch 只剩 54 px 高，垂直方向直接匹配不出任何东西（实测返回 0）。
    # 两档位移只差一帧（横向 54 px、纵向 48 px），给 ±1.5 帧的余量就够。
    margin = int(1.5 * _PX_PER_FRAME[axis])
    near = max(8, int(abs(expected)) - margin)
    far = int(abs(expected)) + margin
    # 符号必须跟按键方向一致：按 D 向右 dx > 0、按 A 向左 dx < 0、按 W 向上 dy < 0。
    # 写死成正方向时，向左扫的整行都会被判成「没走动」，补按反而多走一个全长。
    positive = expected >= 0
    if axis == 0:
        bounds = (near, far, -10, 10) if positive else (-far, -near, -10, 10)
    else:
        bounds = (-10, 10, -far, -near) if positive else (-10, 10, near, far)
    try:
        m = match_overlap(extract_features(a), extract_features(b), bounds, 1)
    except cv2.error:
        return 0.0
    # 纯海/重复纹理时窗内任何位置都能给出中等分数，这种值不能当成「走了这么远」，
    # 否则到边界后仍会记下一张重复瓦片，那一行就比别的行多一张。
    if m[2] < 0.20:
        return 0.0
    return float(m[0]) if axis == 0 else float(m[1])


def _advance(
    runtime: Any, key: str, hold_sec: float, settle: float, prev: np.ndarray, *,
    stall_confirm: int = 2, target_px: float = 0.0, axis: int = 0,
) -> np.ndarray | None:
    """按方向键直到画面真的动过；连续 `stall_confirm` 次仍停滞才返回 None（到达边界）。

    为什么要连续确认：单次按键可能被地图惯性、掉帧或瞬时不响应吃掉，
    只判一次会把「卡了一帧」当成「到边界」，扫描提前结束、全景只剩半张。

    `target_px` > 0 时进入闭环：量一下这次实际走了多远，不足目标就补按一帧的量。
    游戏一帧采一次按键，固定按住时长会落在 n 帧或 n+1 帧上（实测 326 / 380 px），
    两行步长不同会让 rowX 累积宽度差出几百像素，行间配准就整个错位。
    """
    prev_crop = _crop(prev)
    nxt = None
    for _ in range(max(1, int(stall_confirm))):
        step = _hold(runtime, key, hold_sec, settle)
        if step is None:
            return None
        crop = _crop(step)
        nxt = step
        # 比较基准必须是「本格开始前那一帧」，不能换成这次的新图。
        # BPP 的 AdvanceAsync 每次都用同一个 previous 比：换成新图后第二次比的是
        # 「走一格」和「走两格」，画面高度相似会被判成停滞，于是再按第三次，
        # 单格位移变成 2~3 倍（实测 145 -> 245 px），行宽跟着乱，下半张图直接拼不上。
        if not _unchanged(prev_crop, crop):
            break
    else:
        return None

    if target_px <= 0.0:
        return nxt
    px_per_frame = _PX_PER_FRAME[axis]
    # 位移方向由按键决定，测量窗必须跟着走。
    signed_target = target_px if key in ("right", "down") else -target_px

    def _magnitude(a: np.ndarray, b: np.ndarray) -> float:
        return abs(_measure_pan(a, b, axis, signed_target))

    walked = _magnitude(prev_crop, _crop(nxt))
    reference = _crop(nxt)
    for _ in range(2):
        if walked >= target_px * 0.92:
            break
        gap = target_px - walked
        frames = max(1, int(round(gap / px_per_frame)))
        # 补按也要帧对齐：直接给 frames * 16.667ms 会采到 frames+1 帧，
        # 实测就是这么冒出 434 px（8 帧）那一档，比主档多整整一帧。
        extra = _hold(runtime, key, _frame_aligned(frames), settle)
        if extra is None:
            break
        gained = _magnitude(reference, _crop(extra))
        if gained < 1.0:
            break
        walked += gained
        reference = _crop(extra)
        nxt = extra

    if walked < target_px * 0.35:
        # 补了两次还几乎没走：确实到边界了。这里必须返回 None——否则会记下一张
        # 和上一格几乎重复的瓦片，那一行比别的行多一张，row_offset 就整体错位。
        return None
    return nxt


def _seek(runtime: Any, key: str, *, max_steps: int = 14, hold_sec: float = 0.50, settle: float = 0.40) -> np.ndarray | None:
    """一直按方向键到边界（原项目 `CornerSeekHoldMs=500` / `MaxSteps=14`），返回停在边界的帧。"""
    cur = _capture(runtime)
    if cur is None:
        return None
    for _ in range(max_steps):
        nxt = _advance(runtime, key, hold_sec, settle, cur)
        if nxt is None:
            return cur
        cur = nxt
    return cur


def _log(runtime: Any, msg: str) -> None:
    fn = getattr(runtime, "log", None)
    if callable(fn):
        fn(msg)


# 按住时长必须对齐游戏帧，否则位移会在相邻两档之间跳。
# Unity 每帧采样一次按键，60 fps 即 16.667 ms/帧；按住 55 ms 是 3.3 帧，正好卡在
# 3 帧与 4 帧之间，同一段代码能测出 163 px 或 217 px 两种位移（两者速度都是
# 3.25 px/ms，差别就是多采或少采一帧）。
# 实际采到的帧数是 floor(T + δ)，δ 是按下时刻相对帧边界的随机相位 ∈ [0,1)。
# 所以 T 要刚过整数帧一点点（这里取 +0.15 帧）：δ 只有 15% 的区间会多采一帧，
# 取 (n+0.5) 反而是最坏情况，正好 50/50。
_FRAME_SEC = 1.0 / 60.0
# 余量越小越好：多采一帧就是多走 54 px，垂直方向会直接越过 maxY 让行间配准失效。
# 取 0.05 表示只有 5% 的相位会多采一帧。
_FRAME_SLACK = 0.05
# 每帧位移（像素）：实测按住 3 帧走 163 px、4 帧走 217 px，两者折算都是 54.2 px/帧，
# 纵向 3 帧 145 px / 4 帧 196 px 折算 48.3 px/帧。
_PX_PER_FRAME = (54.2, 48.3)
# 本次扫描的预期步长，供拼接器收窄搜索窗用（扫描与拼接不在同一函数）。
LAST_SCAN_STEP: list[float] = [0.0, 0.0]


def _frame_aligned(frames: float) -> float:
    """按帧数折算成秒，并略微超过整帧，把量化抖动的概率压到最低。"""
    return (float(frames) + _FRAME_SLACK) * _FRAME_SEC


def capture_wasd(
    runtime: Any, *, max_rows: int = 24, max_cols: int = 26,
    hold_x: float | None = None, hold_y: float | None = None, settle: float = 0.40,
) -> list[list[np.ndarray]]:
    """按住 S/A 归位左下角，再 W/D 蛇形抓图；每行按扫描顺序保存。"""
    # 直接对齐 BPP 的 HorizontalHoldMs=55 / VerticalHoldMs=50（约 3.3 帧），只把时长挪到
    # 整帧上方一点点，避免卡在两帧交界。步长必须小：横向 3 帧约 163 px 时相邻瓦片重叠
    # 85%，匹配非常稳；曾经放大到 6 帧（379 px）只剩 65% 重叠，score 直接掉到 0.54 附近，
    # 一大半水平边反而判不合格。
    if hold_x is None:
        hold_x = _frame_aligned(3)
    if hold_y is None:
        hold_y = _frame_aligned(3)
    step_x = 3 * _PX_PER_FRAME[0]
    step_y = 3 * _PX_PER_FRAME[1]
    LAST_SCAN_STEP[:] = [step_x, step_y]
    if not prepare_map(runtime):
        _log(runtime, "平面扫描中止：无法确认 M 图与区域加载网格（放大按钮可能没命中）。")
        return []
    _log(runtime, "平面扫描：已开启区域网格并放大到最大，开始归位左下角。")
    cur = _seek(runtime, "down")
    if cur is None:
        _log(runtime, "平面扫描中止：向下归位失败（截帧为空或按键不生效）。")
        return []
    cur = _seek(runtime, "left")
    if cur is None:
        _log(runtime, "平面扫描中止：向左归位失败。")
        return []
    _log(runtime, "平面扫描：已归位左下角，开始蛇形采集。")
    rows: list[list[np.ndarray]] = []
    for r in range(max(1, int(max_rows))):
        row = [_crop(cur)]
        key = "right" if r % 2 == 0 else "left"
        for _ in range(max(1, int(max_cols)) - 1):
            # 不做闭环：BPP 的 AdvanceAsync 就是固定时长 + IsStalled 判边界，
            # 加闭环会让位移随测量误差漂移，比固定时长更不稳。
            nxt = _advance(runtime, key, hold_x, settle, cur)
            if nxt is None:
                break
            row.append(_crop(nxt))
            cur = nxt
        rows.append(row)
        _log(runtime, f"平面扫描：第 {r + 1} 行完成，{len(row)} 张（累计 {sum(len(x) for x in rows)} 张）。")
        if len(rows) >= max_rows:
            break
        # 垂直不做闭环：tile 只有 403 高、行间重叠约 210 px，测量用的模板被压到
        # 六十几像素、又常落在纯海上，量不出来反而会补错帧。固定 4 帧靠 _FRAME_SLACK=0.05
        # 保证 95% 落在 193 px，偶尔多一帧的 242 px 由拼接器的 cross-row 边按内容纠正。
        up = _advance(runtime, "up", hold_y, settle, cur)
        if up is None:
            _log(runtime, "平面扫描：已到地图顶部边界。")
            break
        cur = up
    _log(runtime, f"平面扫描结束：{len(rows)} 行 / {sum(len(x) for x in rows)} 张。")
    return rows


def dump_scan_tiles(rows: Sequence[Sequence[np.ndarray]], root: Path | str, tag: str = "last_scan") -> str:
    """把这次扫描的原始瓦片落盘，供离线复现拼接问题。

    拼图失败时日志只能给一句原因，没有原始数据就无法区分「扫描错」还是「配准错」。
    """
    out = Path(root) / tag
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError:
        return ""
    saved = 0
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            path = out / f"tile_{r:02d}_{c:02d}.png"
            ok, buf = cv2.imencode(".png", im)
            if not ok:
                continue
            try:
                path.write_bytes(buf.tobytes())
                saved += 1
            except OSError:
                continue
    return str(out) if saved else ""


def stitch_wasd(rows: Sequence[Sequence[np.ndarray]], pano_cache: Any, runtime: Any = None) -> bool:
    """走原项目 `StitchSerpentineRows` 全链路拼接：透视矫正 + 全局平差 + 接缝合成。

    为什么不再自己按行叠图：手写的「相邻块中位位移 + Hanning 融合」不做透视矫正，
    也没有全局平差，扫描几行之后误差会累积成整行错位和黑边；原项目用 9 补丁投票匹配
    + 加权最小二乘 + 残差剔除，把误差压到亚像素级。行顺序保持扫描顺序（奇数行反向）。
    """
    if not rows or not rows[0]:
        return False
    total = sum(len(r) for r in rows)
    # 先落盘原始瓦片：拼接失败时这是唯一能离线复现的证据。
    dump_root = getattr(pano_cache, "cache_dir", None)
    if dump_root is not None:
        dumped = dump_scan_tiles(rows, Path(str(dump_root)).parent, "_last_scan")
        if dumped:
            _log(runtime, f"原始瓦片已保存：{dumped}（{total} 张）")
    step = None
    if LAST_SCAN_STEP[0] > 8.0 and LAST_SCAN_STEP[1] > 8.0:
        step = (LAST_SCAN_STEP[0], LAST_SCAN_STEP[1])
    if step:
        _log(runtime, f"平面拼接开始：{len(rows)} 行 / {total} 张，"
                      f"预期步长 {step[0]:.0f}×{step[1]:.0f} px，透视矫正 + 全局平差中…")
    else:
        _log(runtime, f"平面拼接开始：{len(rows)} 行 / {total} 张，透视矫正 + 全局平差中…")
    try:
        pano, valid_mask, summary = stitch_serpentine_rows(rows, expected_step=step)
    except (ValueError, cv2.error) as exc:
        LAST_STITCH_ERROR[0] = f"{type(exc).__name__}: {exc}"
        _log(runtime, f"平面拼接失败：{LAST_STITCH_ERROR[0]}")
        return False
    meta = {
        "stitch_mode": "flat_wasd_rows",
        "tile_count": int(summary["tile_count"]),
        "raw_tile_count": int(summary["raw_tile_count"]),
        "tile_w": int(summary["tile_w"]), "tile_h": int(summary["tile_h"]),
        "canvas_w": int(pano.shape[1]), "canvas_h": int(pano.shape[0]),
        "east_x": float(pano.shape[1]), "west_x": 0.0,
        "south_y": float(pano.shape[0]), "north_y": 0.0,
        "stitch": summary,
        "flat_wasd": {
            "nominal_dx": float(summary["global_dx"]),
            "rows": float(len(summary["row_ids"])),
        },
    }
    if valid_mask is not None:
        meta["valid_mask_shape"] = [int(valid_mask.shape[0]), int(valid_mask.shape[1])]
    pano_cache._set_pano_images(pano)
    pano_cache.meta = meta
    pano_cache.last_raw_tiles = [im for row in rows for im in row]
    _log(
        runtime,
        f"平面拼接完成：{summary['tile_count']} 张 → {pano.shape[1]}×{pano.shape[0]}，"
        f"残差 {summary['median_residual_px']:.2f} px，列距 {summary['global_dx']:.1f} / 行距 {summary['global_dy']:.1f} px，"
        f"水平分 {summary['horizontal_score_p50']:.2f} / 垂直分 {summary['vertical_score_p50']:.2f}。",
    )
    warn = str(summary.get("stitch_warning") or "")
    if warn:
        _log(runtime, f"[警告] 拼接配准不足：{warn}")
    return True


__all__ = ["capture_wasd", "dump_scan_tiles", "prepare_map", "stitch_wasd"]
