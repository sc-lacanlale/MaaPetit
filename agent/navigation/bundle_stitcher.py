"""蛇形地图拼接：透视矫正 + 相位相关配准 + 加权最小二乘全局平差。

移植自 BPP `MapBundleStitcher`（`StitchSerpentineRows` 全链路）。
原项目把「每块先做消失点透视矫正 → 行内横向配准 → 行间竖向配准 → 全局最小二乘 →
残差剔除后重解 → 连通性校验 → 接缝合成 → 最大有效矩形裁剪」串成一条流水线，
本项目此前只做了最近邻平移拼接，所以曲面畸变、错位和黑边都会直接进底图。

坐标约定：所有 `dx/dy` 都是「后一块相对前一块」的位移，像素单位，`+y` 向下。
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .seam_compositor import composite_rows, median

# 与原项目一致的阈值，改动前先核对上游 MapScannerOptions / MapBundleStitcher。
MIN_SCORE_CAP = 0.48          # `Math.Min(0.48, phaseResponseMin)`
VERTICAL_MIN_SCORE = 0.31     # 行间竖直接受下限
VERTICAL_DY_TOLERANCE = 9.0   # 竖向内点一致带（px）
VERTICAL_DY_MAX = -2.0        # 向上翻行时 dy 必须为负
REFINE_SCORE = 0.76           # 低于此分数才用相机增量重测
RESIDUAL_REJECT = 7.0         # cross-row 边残差超过即剔除
INCREMENT_MIN_SAMPLES = 24


def _fit_line(pts: Sequence[tuple[float, float]], keep: np.ndarray) -> tuple[float, float]:
    xs = np.asarray([p[0] for p in pts], dtype=np.float64)[keep]
    ys = np.asarray([p[1] for p in pts], dtype=np.float64)[keep]
    if xs.size == 0:
        return (0.0, 0.0)
    denom = xs.size * float(xs @ xs) - float(xs.sum()) ** 2
    if abs(denom) < 1e-12:
        return (0.0, float(ys.mean()))
    slope = (xs.size * float(xs @ ys) - float(xs.sum()) * float(ys.sum())) / denom
    intercept = (float(ys.sum()) - slope * float(xs.sum())) / xs.size
    return (float(slope), float(intercept))


def _green_line_mask(image: np.ndarray, diff_thresh: float, gb: float, gr: float) -> np.ndarray:
    """绿色网格线掩膜：`G + 0.45R - 1.45B` 减去同尺度模糊后仍明显偏绿。"""
    img = image.astype(np.float32)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    green = g + 0.45 * r - 1.45 * b
    blurred = cv2.GaussianBlur(green, (0, 0), 9.0)
    mask = ((green - blurred) > diff_thresh) & (g > b + gb) & (g > r + gr)
    return (mask.astype(np.uint8)) * 255


def estimate_grid_projection(tiles: Sequence[np.ndarray]) -> tuple[float, float]:
    """用 HoughLinesP 找出所有纵向网格线，拟合消失点斜率，返回 `(cx, k)`。

    `k` 是「每向下 1 px，竖线向内收多少」，`RectifyTiles` 用它做极坐标去透视。
    证据不足时返回 `((w-1)/2, 0)`，调用方据此跳过透视矫正。
    """
    h, w = tiles[0].shape[:2]
    cy = (h - 1) / 2.0
    lines: list[tuple[float, float]] = []

    for image in list(tiles)[: min(8, len(tiles))]:
        mask = _green_line_mask(image, 12.0, 10.0, 9.0)
        found = cv2.HoughLinesP(mask, 1.0, np.pi / 1800.0, 50, h * 0.46, h * 0.09)
        if found is None:
            continue
        for seg in found[:, 0]:
            x1, y1, x2, y2 = (float(v) for v in seg)
            dy = y2 - y1
            if abs(dy) < h * 0.46:
                continue
            slope = (x2 - x1) / dy
            if abs(slope) < 0.18:
                mid_x = (x1 + x2) * 0.5 - slope * ((y1 + y2) * 0.5 - cy)
                lines.append((mid_x, slope))

    if len(lines) < 6:
        return ((w - 1) / 2.0, 0.0)
    min_x = min(p[0] for p in lines)
    max_x = max(p[0] for p in lines)
    if max_x - min_x < w * 0.36:
        return ((w - 1) / 2.0, 0.0)

    keep = np.ones(len(lines), dtype=bool)
    slope = intercept = 0.0
    for limit in (0.015, 0.007, 0.005):
        slope, intercept = _fit_line(lines, keep)
        kept = 0
        k_min_x, k_max_x = np.inf, -np.inf
        new_keep = np.zeros(len(lines), dtype=bool)
        for i, (mid_x, s) in enumerate(lines):
            if abs(s - (slope * mid_x + intercept)) < limit:
                new_keep[i] = True
                kept += 1
                k_min_x = min(k_min_x, mid_x)
                k_max_x = max(k_max_x, mid_x)
        keep = new_keep
        if kept < 6 or (k_max_x - k_min_x) < w * 0.36:
            return ((w - 1) / 2.0, 0.0)

    if slope <= 0 or not (0.025 < slope * h < 0.15) or abs(-intercept / slope - w / 2.0) > w * 0.12:
        return ((w - 1) / 2.0, 0.0)
    return (-intercept / slope, slope)


def rectify_tiles(tiles: Sequence[np.ndarray]) -> tuple[list[np.ndarray], float]:
    """对每块做统一的消失点逆映射，消除「越靠上越窄」的透视收缩。"""
    h, w = tiles[0].shape[:2]
    cx, k = estimate_grid_projection(tiles)
    if k == 0.0:
        return [t.copy() for t in tiles], 0.0

    cy = (h - 1) / 2.0
    margin_x = int(np.ceil(max(cx, w - cx) * k * cy)) + 2
    margin_y = int(np.ceil(cy * cy * k)) + 2
    out_w = ((w - 2 * margin_x) // 2) * 2
    out_h = ((h - 2 * margin_y) // 2) * 2
    if out_w <= 8 or out_h <= 8:
        return [t.copy() for t in tiles], 0.0

    yy = (np.arange(out_h, dtype=np.float64) + margin_y)[:, None]
    xx = (np.arange(out_w, dtype=np.float64) + margin_x)[None, :]
    inv_scale = 1.0 / (1.0 - k * (yy - cy))
    map_x = (cx + (xx - cx) * inv_scale).astype(np.float32)
    map_y = np.broadcast_to((cy + (yy - cy) * inv_scale).astype(np.float32), (out_h, out_w))

    out = [cv2.remap(t, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT) for t in tiles]
    return out, k


def extract_features(image: np.ndarray) -> np.ndarray:
    """`0.6G + 0.6R - 0.2B` 去低频，得到对光照不敏感的高频特征。"""
    img = image.astype(np.float32)
    signal = 0.60 * img[:, :, 1] + 0.60 * img[:, :, 2] - 0.20 * img[:, :, 0]
    return signal - cv2.GaussianBlur(signal, (0, 0), 11.0)


def _unique_linspace(start: int, stop: int, num: int) -> list[int]:
    if stop <= start:
        return [start]
    vals: list[int] = []
    for i in range(num):
        v = int(start + (stop - start) * (i / float(num - 1)))
        if not vals or vals[-1] != v:
            vals.append(v)
    return vals


def match_overlap(
    previous: np.ndarray, current: np.ndarray, bounds: tuple[int, int, int, int],
    scale: int = 1, prefer_consistent_patches: bool = False,
) -> tuple[float, float, float]:
    """9 块纹理补丁投票的模板匹配，返回 `(dx, dy, score)`。

    单块匹配容易被大片同色地形骗到；9 块按纹理强度加权投票，再把峰值做亚像素插值，
    这样即使地图上有大面积纯色，只要有几块树/建筑就能定住位移。
    """
    min_x, max_x, min_y, max_y = bounds
    min_x, max_x = int(round(min_x / scale)), int(round(max_x / scale))
    min_y, max_y = int(round(min_y / scale)), int(round(max_y / scale))

    h, w = current.shape[:2]
    pad = max(5, 24 // scale)
    x1 = pad - min(0, min_x)
    x2 = w - pad - max(0, max_x)
    y1 = pad - min(0, min_y)
    y2 = h - pad - max(0, max_y)
    patch_w = min(w // 4, (x2 - x1) // 2)
    patch_h = min(h // 3, (y2 - y1) // 2)
    if patch_w < 24 or patch_h < 16:
        return (0.0, 0.0, 0.0)

    ys = _unique_linspace(y1, y2 - patch_h, 3)
    xs = _unique_linspace(x1, x2 - patch_w, 3)

    votes: list[np.ndarray] = []
    strengths: list[float] = []
    for y in ys:
        for x in xs:
            patch = current[y:y + patch_h, x:x + patch_w]
            texture = float(patch.std())
            if texture < 0.85:
                continue
            roi_x, roi_y = x + min_x, y + min_y
            roi_w, roi_h = patch_w + (max_x - min_x), patch_h + (max_y - min_y)
            if roi_x < 0 or roi_y < 0 or roi_x + roi_w > previous.shape[1] or roi_y + roi_h > previous.shape[0]:
                continue
            roi = previous[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
            if roi.shape[0] < patch_h or roi.shape[1] < patch_w:
                continue
            votes.append(cv2.matchTemplate(roi.astype(np.float32), patch.astype(np.float32), cv2.TM_CCOEFF_NORMED))
            strengths.append(float(min(10.0, texture) ** 1.5))

    if not votes:
        return (0.0, 0.0, 0.0)

    sh, sw = votes[0].shape[:2]
    if prefer_consistent_patches and len(votes) >= 3:
        # 取每个位置「较大一半投票」的均值：允许少数补丁被水波/动画污染。
        stack = np.stack([v[:sh, :sw] for v in votes], axis=0)
        cut = len(votes) // 2
        score_map = np.sort(stack, axis=0)[cut:].mean(axis=0)
    else:
        total = sum(strengths)
        score_map = np.zeros((sh, sw), dtype=np.float64)
        for v, s in zip(votes, strengths):
            score_map += v[:sh, :sw] * (s / total)
        score_map = score_map.astype(np.float32)

    _, max_score, _, max_loc = cv2.minMaxLoc(score_map)
    mx, my = int(max_loc[0]), int(max_loc[1])
    dx = float(mx + min_x)
    dy = float(my + min_y)

    if 0 < mx < sw - 1:
        left, center, right = (float(score_map[my, mx - 1]), float(score_map[my, mx]), float(score_map[my, mx + 1]))
        if left + right < 2.0 * center:
            dx += 0.5 * (left - right) / (left + right - 2.0 * center)
    if 0 < my < sh - 1:
        up, center, down = (float(score_map[my - 1, mx]), float(score_map[my, mx]), float(score_map[my + 1, mx]))
        if up + down < 2.0 * center:
            dy += 0.5 * (up - down) / (up + down - 2.0 * center)

    return (dx * scale, dy * scale, float(max_score))


def infer_camera_increment(matches: Sequence[tuple[float, float, float]]) -> float | None:
    """从位移集合里反推「相机每按一次键移动的像素数」。

    单次按键可能因为惯性或掉帧移动 1~3 个步长，所以要找一个 step 使绝大多数位移
    都落在它的整数倍上，并且至少有两个相邻倍数都被用到（否则退化解无穷多）。
    """
    shifts = [abs(dx) for dx, _dy, score in matches if score >= 0.63 and abs(dx) > 4.0]
    if len(shifts) < INCREMENT_MIN_SAMPLES:
        return None
    shifts_arr = np.asarray(shifts, dtype=np.float64)
    typical = float(np.median(shifts_arr))

    best: float | None = None
    best_error = np.inf
    for s in range(256):
        step = (0.18 + 0.30 * s / 255.0) * typical
        if step <= 0:
            continue
        counts = np.round(shifts_arr / step).astype(np.int64)
        errors = np.abs(shifts_arr - counts * step)
        agree = (counts > 0) & (errors < 0.045 * step)
        if agree.sum() / shifts_arr.size < 0.88:
            continue
        modes: dict[int, int] = {}
        for c in counts[agree]:
            modes[int(c)] = modes.get(int(c), 0) + 1
        if not any(k >= 1 and v >= 5 and modes.get(k + 1, 0) >= 5 for k, v in modes.items()):
            continue
        med_err = float(np.median(errors))
        if med_err < best_error:
            best_error = med_err
            ratios = shifts_arr[agree] / counts[agree]
            best = float(np.median(ratios))
    return best


def solve_positions(
    count: int, edges: Sequence[tuple[int, int, float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """加权最小二乘 + IRLS 求所有块的绝对位置；块 0 锚定在原点。

    `edges[e] = (i, j, dx, dy, weight)` 表示「j 相对 i 位移 (dx, dy)」。
    """
    m = len(edges)
    positions = np.zeros((count, 2), dtype=np.float64)
    residuals = np.zeros(m, dtype=np.float64)
    base_w = np.asarray([e[4] for e in edges], dtype=np.float64) if m else np.zeros(0)
    robust = base_w.copy()

    for _ in range(5):
        a = np.zeros((count, count), dtype=np.float64)
        rhs = np.zeros((count, 2), dtype=np.float64)
        a[0, 0] += 1.0  # 锚点，消除整体平移自由度
        for e in range(m):
            i, j, dx, dy, _w = edges[e]
            w = robust[e]
            a[i, i] += w
            a[j, j] += w
            a[i, j] -= w
            a[j, i] -= w
            rhs[i, 0] -= w * dx
            rhs[j, 0] += w * dx
            rhs[i, 1] -= w * dy
            rhs[j, 1] += w * dy
        try:
            sol = np.linalg.solve(a, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(a, rhs, rcond=None)[0]
        positions = sol
        for e in range(m):
            i, j, dx, dy, _w = edges[e]
            ex = (positions[j, 0] - positions[i, 0]) - dx
            ey = (positions[j, 1] - positions[i, 1]) - dy
            res = float(np.hypot(ex, ey))
            residuals[e] = res
            robust[e] = base_w[e] * min(1.0, 2.5 / max(res, 0.01))
    return positions, residuals


def largest_valid_rect(valid_mask: np.ndarray) -> tuple[int, int, int, int]:
    """单调栈求全 1 最大矩形，返回 `(x1, y1, x2, y2)`。"""
    h, w = valid_mask.shape[:2]
    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best = (0, 0, w, h)
    for y in range(h):
        heights = np.where(valid_mask[y] > 0, heights + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            cur = int(heights[x]) if x < w else 0
            while stack and heights[stack[-1]] >= cur:
                idx = stack.pop()
                hh = int(heights[idx])
                start = stack[-1] + 1 if stack else 0
                area = hh * (x - start)
                if area > best_area:
                    best_area = area
                    best = (start, y - hh + 1, x, y + 1)
            stack.append(x)
    return best


def _is_pure_ocean_tile(image: np.ndarray) -> bool:
    h, w = image.shape[:2]
    top_h = (h * 3) // 4
    b = image[:, :, 0].astype(np.int16)
    g = image[:, :, 1].astype(np.int16)
    blue_top = float(np.count_nonzero(b[:top_h] > g[:top_h] + 10)) / max(1, top_h * w)
    green_all = float(np.count_nonzero(g > b + 8)) / max(1, h * w)
    return blue_top >= 0.85 and green_all < 0.015


def _is_top_half_ocean_tile(image: np.ndarray) -> bool:
    h, w = image.shape[:2]
    half_h = h // 2
    b = image[:half_h, :, 0].astype(np.int16)
    g = image[:half_h, :, 1].astype(np.int16)
    return float(np.count_nonzero(b > g + 12)) / max(1, half_h * w) >= 0.85


def stitch_serpentine_rows(
    rows: Sequence[Sequence[np.ndarray]], phase_response_min: float = 0.55,
    expected_step: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """主入口：蛇形扫图行 → 配准 → 平差 → 合成，返回 `(canvas, valid_mask, summary)`。

    `expected_step` 是扫描时的预期位移（像素）。传了就按它收窄搜索窗：地图上有成排
    等距的方块平台，宽窗会把匹配吸到隔壁那一排上（实测真实步长 192 px 被拉成 216 px）。
    """
    row_ids: list[list[int]] = []
    originals: list[np.ndarray] = []
    for row in rows:
        if not row:
            raise ValueError("map scan contains an empty row")
        ids = list(range(len(originals), len(originals) + len(row)))
        originals.extend(row)
        row_ids.append(ids)
    if not originals:
        raise ValueError("cannot stitch empty serpentine rows")

    first_shape = originals[0].shape
    if any(t.shape != first_shape for t in originals):
        raise ValueError("game viewport size changed while capturing the map")

    images, projection = rectify_tiles(originals)
    features = [extract_features(im) for im in images]
    half = [cv2.pyrDown(f.astype(np.float32)) for f in features]

    h, w = images[0].shape[:2]
    edges: list[tuple[int, int, float, float, float]] = []
    links: list[str] = []
    scores: list[float] = []

    def _measure(i: int, j: int, bounds: tuple[int, int, int, int]) -> tuple[float, float, float]:
        coarse = match_overlap(half[i], half[j], bounds, scale=2)
        if coarse[2] <= 0:
            return coarse
        rx, ry = int(round(coarse[0])), int(round(coarse[1]))
        return match_overlap(
            features[i], features[j],
            (max(bounds[0], rx - 5), min(bounds[1], rx + 5), max(bounds[2], ry - 5), min(bounds[3], ry + 5)),
            scale=1,
        )

    min_score = min(0.48, float(phase_response_min))
    max_x, max_y = int(w * 0.42), int(h * 0.57)
    row_bounds: tuple[int, int, int, int] = (-3, max_x, -3, 3)
    row_bounds_rev: tuple[int, int, int, int] = (-max_x, 3, -3, 3)
    exp_x = exp_y = 0.0
    if expected_step is not None:
        exp_x, exp_y = float(expected_step[0]), float(expected_step[1])
        if exp_x > 8.0:
            lo, hi = int(exp_x * 0.70), int(exp_x * 1.30)
            row_bounds = (lo, hi, -8, 8)
            row_bounds_rev = (-hi, -lo, -8, 8)
        if exp_y > 8.0:
            max_y = min(max_y, int(exp_y * 1.35))

    measured_rows: list[list[tuple[float, float, float]]] = []
    for r, ids in enumerate(row_ids):
        bounds = row_bounds if r % 2 == 0 else row_bounds_rev
        measured_rows.append([_measure(ids[k], ids[k + 1], bounds) for k in range(len(ids) - 1)])

    # 窄窗是按预期步长猜的，实际步长偏出 ±30% 时匹配只会被截到窗边。判据不能看分数：
    # 大片同色地形在窗内随便哪个位置都能给出高分。要看位移中位数有没有贴着窗边——
    # 贴边就说明真实步长在窗外，这时退回原项目的宽窗，靠全局平差至少拼得出一张图。
    window_fallback = False
    if exp_x > 8.0:
        xs = sorted(abs(m[0]) for row in measured_rows for m in row if m[2] > 0)
        if xs:
            med = xs[len(xs) // 2]
            if med < exp_x * 0.74 or med > exp_x * 1.26:
                window_fallback = True
    if window_fallback:
        wide = [(-3, int(w * 0.42), -3, 3), (-int(w * 0.42), 3, -3, 3)]
        measured_rows = [
            [_measure(ids[k], ids[k + 1], wide[r % 2]) for k in range(len(ids) - 1)]
            for r, ids in enumerate(row_ids)
        ]
        max_x, max_y = int(w * 0.42), int(h * 0.57)

    increment = infer_camera_increment([m for row in measured_rows for m in row])
    widths: list[float] = []
    row_x = np.zeros(len(images), dtype=np.float64)
    # 行内累积位移作为兜底位置：水平匹配分数低时仍能靠它定位。
    row_y_dy: list[float] = []

    for r, ids in enumerate(row_ids):
        for k in range(len(ids) - 1):
            i, j = ids[k], ids[k + 1]
            dx, _dy, score = measured_rows[r][k]
            if increment is not None and score < REFINE_SCORE:
                nominal = round(dx / increment) * increment
                drift = abs(dx - nominal)
                if nominal != 0 and drift < increment * 0.24 and (drift > 5.0 or score < min_score):
                    rx = int(round(nominal))
                    refined = match_overlap(features[i], features[j], (rx - 4, rx + 4, -3, 3), 1, True)
                    if refined[2] >= min_score:
                        dx, _dy, score = refined
            weight = max(0.025, score * score) if score >= min_score else 0.025
            edges.append((i, j, dx, 0.0, weight))
            links.append("horizontal")
            scores.append(score)
            row_x[j] = row_x[i] + dx
        row_slice = row_x[ids]
        row_x[ids] -= row_slice.min()
        widths.append(float(row_slice.max() - row_slice.min()))

    # 去掉尾部的纯海洋/窄边行：向北扫到海面时经常多扫一两行空地图。
    excluded: list[int] = []
    while len(row_ids) >= 3:
        tail = row_ids[-1]
        med_prev = median(widths[:-1])
        is_narrow = widths[-1] < med_prev * 0.85
        is_single = len(tail) <= 1
        is_ocean = all(_is_pure_ocean_tile(images[i]) for i in tail)
        is_fringe = is_narrow and all(_is_top_half_ocean_tile(images[i]) for i in tail)
        if not (is_ocean or is_fringe or is_single):
            break
        excluded = list(tail) + excluded
        row_ids.pop()
        widths.pop()

    active = len(images)
    if excluded:
        active = excluded[0]
        images = images[:active]
        features = features[:active]
        half = half[:active]
        keep = [(e, l, s) for e, l, s in zip(edges, links, scores) if e[1] < active]
        edges = [e for e, _l, _s in keep]
        links = [l for _e, l, _s in keep]
        scores = [s for _e, _l, s in keep]

    for r in range(len(row_ids) - 1):
        below, above = row_ids[r], row_ids[r + 1]
        row_offset = row_x[below[-1]] - row_x[above[0]]
        y_pairs: list[tuple[int, int, int]] = []
        for j in above:
            # 先按 rowX 距离挑最近的几个候选，再用内容相似度定夺。
            # 只信 rowX 是不行的：两次按键的位移会差一帧（54 px），累积到行尾
            # 就是几百像素的 row_offset 偏差，最近的块反而是隔壁那一格。
            near = sorted(below, key=lambda cand: abs(row_x[j] + row_offset - row_x[cand]))[:3]
            best_i, best_score = near[0], -1.0
            for cand in near:
                rx = int(round(row_x[j] + row_offset - row_x[cand]))
                if abs(rx) > w * 0.42:
                    continue
                probe = match_overlap(half[cand], half[j], (rx - 90, rx + 90, -max_y, 1), 2)
                if probe[2] > best_score:
                    best_i, best_score = cand, probe[2]
            rx = int(round(row_x[j] + row_offset - row_x[best_i]))
            if abs(rx) <= w * 0.42:
                y_pairs.append((best_i, j, rx))
        if not y_pairs:
            raise ValueError(f"rows {r} and {r + 1} have no overlap")

        sample_idx = _unique_linspace(0, len(y_pairs) - 1, min(9, len(y_pairs)))
        trials = [_measure(*y_pairs[idx][:2], (y_pairs[idx][2] - 85, y_pairs[idx][2] + 85, -max_y, 1))
                  for idx in sample_idx]
        candidates = [m for m in trials if m[2] >= VERTICAL_MIN_SCORE and m[1] < VERTICAL_DY_MAX]

        def _support(c: tuple[float, float, float]) -> float:
            return sum(m[2] * m[2] for m in candidates if abs(m[1] - c[1]) <= VERTICAL_DY_TOLERANCE)

        peak = max(candidates, key=_support) if candidates else None
        inliers = ([m for m in candidates if abs(m[1] - peak[1]) <= VERTICAL_DY_TOLERANCE]
                   if peak is not None else [])
        agreed = len(inliers) >= min(2, len(trials)) and len(inliers) > 0

        if agreed:
            dy = median([m[1] for m in inliers])
            med_score = median([m[2] for m in inliers])
            turn_weight = 4.0
        else:
            # 行间配不上就整次作废太亏：实机总有纯海格子、海浪动画或行列数不齐，
            # 让某一对配不上很常见。这里退回「上一行的位移」或「预期步长」，
            # 权重降到最低，交给 cross-row 边和全局平差把它拉正。
            dy = row_y_dy[-1] if row_y_dy else -abs(exp_y if exp_y > 8.0 else float(h) * 0.45)
            med_score = 0.0
            turn_weight = 0.4

        edges.append((below[-1], above[0], 0.0, dy, turn_weight))
        links.append("turn")
        scores.append(med_score)
        row_y_dy.append(dy)
        if abs(widths[r] - widths[r + 1]) <= 25.0:
            edges.append((below[0], above[-1], 0.0, dy, 0.5))
            links.append("boundary")
            scores.append(1.0)

        ry = int(round(dy))
        for i, j, rx in y_pairs:
            res = _measure(i, j, (rx - 75, rx + 75, ry - 9, ry + 9))
            if res[2] >= min_score and abs(res[1] - dy) < 5.5:
                edges.append((i, j, res[0], dy, res[2] * res[2]))
                links.append("cross-row")
                scores.append(res[2])

    positions, residuals = solve_positions(active, edges)
    # 跨行边残差过大多半是配错了邻块，剔掉再解一次比整体抬升残差稳。
    filtered = [
        (e, l, s, r) for e, l, s, r in zip(edges, links, scores, residuals)
        if not (l == "cross-row" and r > RESIDUAL_REJECT)
    ]
    if len(filtered) != len(edges):
        edges = [f[0] for f in filtered]
        links = [f[1] for f in filtered]
        scores = [f[2] for f in filtered]
        positions, residuals = solve_positions(active, edges)

    # 连通性：按 score（而不是平方后的 weight）判定，与原项目一致。
    verified = [set() for _ in range(active)]
    for e, link, sc, res in zip(edges, links, scores, residuals):
        i, j = e[0], e[1]
        if link != "boundary" and res <= RESIDUAL_REJECT and (sc >= min_score or link == "turn"):
            verified[i].add(j)
            verified[j].add(i)
    seen = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nb in verified[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)

    if len(seen) != active:
        # 实机扫描的行列数不齐（14/13/15…），边界块容易匹配不到；
        # 直接抛异常会让整次两分钟扫描白费。用「行内累积位移 + 行间 turn 位移」
        # 给孤立块补位置，它们在画布上仍落在正确网格里，只是权重最低。
        row_index = {idx: r for r, ids in enumerate(row_ids) for idx in ids}
        cum_y = [0.0]
        for dy in row_y_dy:
            cum_y.append(cum_y[-1] + dy)
        for k in range(active):
            if k in seen:
                continue
            r = row_index.get(k)
            if r is None or r >= len(cum_y):
                continue
            positions[k, 0] = row_x[k]
            positions[k, 1] = cum_y[r]
        summary_warn = f"only {len(seen)}/{active} tiles verified, rest placed by row accumulation"
    else:
        summary_warn = ""

    origins: list[tuple[int, int]] = []
    for k in range(active):
        origins.append((int(round(positions[k, 0])), int(round(positions[k, 1]))))
    min_ox = min(o[0] for o in origins)
    min_oy = min(o[1] for o in origins)
    origins = [(o[0] - min_ox, o[1] - min_oy) for o in origins]

    pairs = [(e[0], e[1]) for e, link, res in zip(edges, links, residuals)
             if link != "boundary" and res < RESIDUAL_REJECT]
    canvas, mask = composite_rows(images, origins, row_ids, pairs)
    x1, y1, x2, y2 = largest_valid_rect(mask)
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = 0, 0, canvas.shape[1], canvas.shape[0]
    cropped = np.ascontiguousarray(canvas[y1:y2, x1:x2])
    cropped_mask = np.ascontiguousarray(mask[y1:y2, x1:x2])

    horizontal = [abs(e[2]) for e, l in zip(edges, links) if l == "horizontal"]
    vertical = [abs(e[3]) for e, l in zip(edges, links) if l == "turn"]
    summary = {
        "tile_count": active,
        "raw_tile_count": sum(len(r) for r in rows),
        "edge_count": len(edges),
        "median_residual_px": round(float(np.median(residuals)) if len(residuals) else 0.0, 3),
        "projection_slope": float(projection),
        "tile_w": int(w),
        "tile_h": int(h),
        "crop_box": [int(x1), int(y1), int(x2), int(y2)],
        "global_dx": round(median(horizontal), 2),
        "global_dy": round(median(vertical), 2),
        "camera_increment_px": None if increment is None else round(float(increment), 3),
        "excluded_ocean_fringe_tiles": [int(v) for v in excluded],
        "row_ids": [list(r) for r in row_ids],
        "origins": [list(o) for o in origins],
        "verified_tiles": len(seen),
        "stitch_warning": summary_warn,
        "window_fallback": bool(window_fallback),
        "horizontal_score_p50": round(median([scores[e] for e, l in enumerate(links) if l == "horizontal"]), 3),
        "vertical_score_p50": round(median([scores[e] for e, l in enumerate(links) if l == "turn"]), 3),
    }
    return cropped, cropped_mask, summary


__all__ = [
    "estimate_grid_projection", "extract_features", "infer_camera_increment",
    "largest_valid_rect", "match_overlap", "rectify_tiles", "solve_positions",
    "stitch_serpentine_rows",
]
