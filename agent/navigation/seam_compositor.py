"""条带接缝合成：视口明暗校正 + 动态规划接缝 + 兼容区域羽化。

移植自 BPP `MapSeamCompositor`（`FitViewportShading` / `CanopyMask` / `MinimumSeam` /
`FindSeam` / `JoinStrips` / `CompositeRows`）。

为什么需要：M 图每屏都有径向暗角和轻微亮度漂移，直接按位置覆盖会在重叠带留下
明显的亮暗分界和错位重影。原项目用「全局 8 项亮度多项式」先把亮度拉平，再用
中心偏置的 DP 接缝把切缝藏在纹理一致处，最后只对颜色接近的区域做羽化混合。
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

_SEAM_OFFSETS: tuple[int, ...] = (0, -1, 1, -2, 2)
_SHADING_TERMS = 8
# 冠层（树冠）HSV 范围：原项目靠它避免把切缝切进树冠，避免出现半棵树。
_CANOPY_LO = (26, 97, 80)
_CANOPY_HI = (46, 255, 255)


def median(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    return float(np.median(arr)) if arr.size else 0.0


# --------------------------------------------------------------------------------------
# 视口明暗校正
# --------------------------------------------------------------------------------------
def _shading_basis(x: np.ndarray, y: np.ndarray, w: int, h: int) -> np.ndarray:
    """归一化坐标上的 8 项多项式基：`x, y, x², y², x⁴, y⁴, x⁶, x²y²`。"""
    xn = (2.0 * x + 1.0) / float(w) - 1.0
    yn = (2.0 * y + 1.0) / float(h) - 1.0
    x2 = xn * xn
    y2 = yn * yn
    return np.stack([xn, yn, x2, y2, x2 * x2, y2 * y2, x2 * x2 * x2, x2 * y2], axis=-1)


def _shading_gain_field(param: np.ndarray, h: int, w: int) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w]
    basis = _shading_basis(xs.astype(np.float64), ys.astype(np.float64), w, h)
    dot = basis @ param
    return np.clip(np.exp(-dot), 0.84, 1.70).astype(np.float32)


def fit_viewport_shading(
    images: Sequence[np.ndarray], origins: Sequence[tuple[int, int]],
    pairs: Sequence[tuple[int, int]],
) -> np.ndarray | None:
    """用重叠区的亮度比拟合 8 项亮度场；样本不足 200 时返回 None（不做校正）。"""
    if not images:
        return None
    h, w = images[0].shape[:2]
    stride = max(8, min(h, w) // 30)
    smoothed = [cv2.blur(im, (9, 9)) for im in images]

    design: list[np.ndarray] = []
    response: list[float] = []

    for i, j in pairs:
        dx = origins[j][0] - origins[i][0]
        dy = origins[j][1] - origins[i][1]
        x1 = max(5, dx + 5)
        x2 = min(w - 5, w + dx - 5)
        y1 = max(5, dy + 5)
        y2 = min(h - 5, h + dy - 5)
        if x1 >= x2 or y1 >= y2:
            continue
        sm_i, sm_j = smoothed[i], smoothed[j]
        raw_i, raw_j = images[i], images[j]
        for y in range(y1, y2, stride):
            yj = y - dy
            if not (0 <= yj < h):
                continue
            for x in range(x1, x2, stride):
                xj = x - dx
                if not (0 <= xj < w):
                    continue
                a = sm_i[y, x].astype(np.float64)
                b = sm_j[yj, xj].astype(np.float64)
                a_level = float(a.sum())
                b_level = float(b.sum())
                # 过暗像素信噪比不足；接近饱和的像素会截断亮度比。
                if a_level <= 45.0 or b_level <= 45.0:
                    continue
                if a.max() >= 250.0 or b.max() >= 250.0:
                    continue
                # 色度不一致说明不是同一处地物，亮度比无意义。
                color_diff = float(np.max(np.abs(a * b_level - b * a_level)))
                if color_diff > 0.017 * a_level * b_level:
                    continue
                # 只在平坦区域采样：模糊前后差太大说明有边缘，亮度受结构影响。
                if float(np.max(np.abs(a - raw_i[y, x]))) >= 7.0:
                    continue
                if float(np.max(np.abs(b - raw_j[yj, xj]))) >= 7.0:
                    continue
                ba = _shading_basis(np.array(float(x)), np.array(float(y)), w, h)
                bb = _shading_basis(np.array(float(xj)), np.array(float(yj)), w, h)
                design.append(ba - bb)
                response.append(float(np.log(a_level / b_level)))

    n = len(response)
    if n < 200:
        return None

    design_arr = np.asarray(design, dtype=np.float64)
    resp_arr = np.asarray(response, dtype=np.float64)
    weights = np.ones(n, dtype=np.float64)
    param = np.zeros(_SHADING_TERMS, dtype=np.float64)
    reg = max(0.01, n * 1e-6)

    for _ in range(5):
        wd = design_arr * weights[:, None]
        normal = wd.T @ design_arr
        normal += np.eye(_SHADING_TERMS) * reg
        rhs = wd.T @ resp_arr
        try:
            param = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            return None
        residuals = np.abs(resp_arr - design_arr @ param)
        # IRLS：残差越大权重越低，压掉树影/文字造成的离群样本。
        weights = np.minimum(1.0, 0.022 / np.maximum(residuals, 1e-6))

    return _shading_gain_field(param, h, w)


def _apply_gain(image: np.ndarray, gain: np.ndarray) -> np.ndarray:
    out = image.astype(np.float32) * gain[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _canopy_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, _CANOPY_LO, _CANOPY_HI)


# --------------------------------------------------------------------------------------
# 接缝路由
# --------------------------------------------------------------------------------------
def _minimum_seam(cost: np.ndarray) -> np.ndarray:
    """逐行 DP 求最小代价路径，`cost` 形状 `(h, w)`，返回每列索引。"""
    h, w = cost.shape
    previous = cost[0].astype(np.float32).copy()
    parents = np.zeros((h, w), dtype=np.int8)

    for y in range(1, h):
        best = np.full(w, np.inf, dtype=np.float32)
        best_step = np.zeros(w, dtype=np.int8)
        for d in _SEAM_OFFSETS:
            if d == 0:
                cand = previous.copy()
            else:
                cand = np.full(w, np.inf, dtype=np.float32)
                if d > 0:
                    cand[:-d] = previous[d:]
                else:
                    cand[-d:] = previous[:d]
            cand = cand + abs(d) * 0.8
            better = cand < best
            best = np.where(better, cand, best)
            best_step = np.where(better, np.int8(d), best_step)
        previous = cost[y].astype(np.float32) + best
        parents[y] = best_step

    seam = np.zeros(h, dtype=np.int32)
    end = int(np.argmin(previous))
    seam[h - 1] = end
    for y in range(h - 1, 0, -1):
        seam[y - 1] = seam[y] + int(parents[y, seam[y]])
        seam[y - 1] = max(0, min(w - 1, seam[y - 1]))
    return seam


def _find_seam(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """在 `a`/`b` 的重叠区找接缝，返回 `a` 坐标系下每行的 x 坐标。"""
    h, w = a.shape[:2]
    sw, sh = (w + 1) // 2, (h + 1) // 2
    a_small = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
    b_small = cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA)

    diff = cv2.absdiff(a_small, b_small)
    kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grad_a = cv2.morphologyEx(a_small, cv2.MORPH_GRADIENT, kernel3)
    grad_b = cv2.morphologyEx(b_small, cv2.MORPH_GRADIENT, kernel3)

    # 差异越大越躲开；边缘处再加权，避免把切缝切在地物轮廓上。
    raw_cost = diff.max(axis=2).astype(np.float32) + 0.6 * np.maximum(
        grad_a.max(axis=2), grad_b.max(axis=2)
    ).astype(np.float32)
    object_cost = cv2.GaussianBlur(raw_cost, (0, 0), 1.4)

    canopy = cv2.bitwise_or(_canopy_mask(a_small), _canopy_mask(b_small))
    crowns = cv2.dilate(canopy, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    # 中心偏置：接缝靠中间可以让两侧羽化带等宽，边缘优先留给内容。
    t = np.linspace(-1.0, 1.0, sw) if sw > 1 else np.zeros(1)
    center_cost = (22.0 * t * t).astype(np.float32)
    total = object_cost + center_cost[None, :] + np.where(crowns > 0, 95.0, 0.0).astype(np.float32)

    seam_small = _minimum_seam(total)
    fy = (np.arange(h) + 0.5) * sh / float(h) - 0.5
    idx0 = np.clip(np.floor(fy).astype(np.int32), 0, sh - 1)
    idx1 = np.clip(idx0 + 1, 0, sh - 1)
    frac = np.clip(fy - np.floor(fy), 0.0, 1.0)
    val = seam_small[idx0] * (1.0 - frac) + seam_small[idx1] * frac
    return ((val + 0.5) * w / float(sw) - 0.5).astype(np.float32)


# --------------------------------------------------------------------------------------
# 条带拼接
# --------------------------------------------------------------------------------------
def _join_strips(
    strips: Sequence[np.ndarray], starts: Sequence[int], spans: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """按 `starts`/`spans` 拼接条带，重叠区用 DP 接缝 + 兼容区羽化。"""
    h, tile_w = strips[0].shape[:2]
    w = int(max(starts)) + tile_w
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    coverage = np.zeros((h, w), dtype=np.uint8)

    y1, y2 = spans[0]
    canvas[y1:y2, starts[0]:starts[0] + tile_w] = strips[0][y1:y2]
    coverage[y1:y2, starts[0]:starts[0] + tile_w] = 255

    kernel7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    for i in range(1, len(strips)):
        a, b = strips[i - 1], strips[i]
        start_a, start_b = int(starts[i - 1]), int(starts[i])
        y1, y2 = spans[i]
        common_y1 = max(y1, spans[i - 1][0])
        common_y2 = min(y2, spans[i - 1][1])

        left = max(start_b, start_a + tile_w // 2)
        right = min(start_a + tile_w, start_b + (tile_w + 1) // 2)
        seam = np.full(y2 - y1, (left + right) * 0.5, dtype=np.float32)

        if left < right and common_y1 < common_y2:
            sub_a = a[common_y1:common_y2, left - start_a:right - start_a]
            sub_b = b[common_y1:common_y2, left - start_b:right - start_b]
            if sub_a.size and sub_b.size and sub_a.shape == sub_b.shape:
                local = _find_seam(sub_a, sub_b)
                seam[common_y1 - y1:common_y2 - y1] = left + local

        # 接缝右侧（或尚无覆盖处）一律取 B 的像素。
        rows = np.arange(y1, y2)
        cols_b = np.arange(tile_w)
        gx = start_b + cols_b
        take = (gx[None, :] >= seam[:, None]) | (coverage[rows][:, start_b:start_b + tile_w] == 0)
        target = canvas[rows][:, start_b:start_b + tile_w]
        source = b[y1:y2]
        target[take] = source[take]
        canvas[rows, start_b:start_b + tile_w] = target
        coverage[y1:y2, start_b:start_b + tile_w] = 255

        # 只有颜色接近的区域才羽化，纹理不一致时硬切换反而更干净。
        radius = min(70, (start_b - start_a) // 3)
        if radius < 2 or common_y1 >= common_y2:
            continue
        lo_x = max(start_b, int(np.min(seam)) - radius)
        hi_x = min(start_a + tile_w, int(np.max(seam)) + radius + 1)
        if lo_x >= hi_x:
            continue

        fw, fh = hi_x - lo_x, common_y2 - common_y1
        aa = a[common_y1:common_y2, lo_x - start_a:lo_x - start_a + fw]
        bb = b[common_y1:common_y2, lo_x - start_b:lo_x - start_b + fw]
        if aa.shape[:2] != (fh, fw) or bb.shape[:2] != (fh, fw):
            continue
        diff_max = cv2.absdiff(aa, bb).max(axis=2).astype(np.float32)
        compat_raw = np.clip((33.0 - diff_max) / 19.0, 0.0, 1.0).astype(np.float32)
        compat = cv2.erode(compat_raw, kernel7)
        canopy_union = cv2.bitwise_or(_canopy_mask(aa), _canopy_mask(bb))
        comp = np.where(canopy_union != 0, 0.0, compat).astype(np.float32)

        seam_rows = seam[common_y1 - y1:common_y2 - y1][:, None]
        gxs = (lo_x + np.arange(fw))[None, :]
        dist = gxs - seam_rows
        t = np.clip((dist + radius) / (2.0 * radius), 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        mix = ((dist >= 0).astype(np.float32)) * (1.0 - comp) + smooth.astype(np.float32) * comp
        blended = aa.astype(np.float32) + mix[:, :, None] * (bb.astype(np.float32) - aa.astype(np.float32))
        canvas[common_y1:common_y2, lo_x:lo_x + fw] = np.clip(blended, 0, 255).astype(np.uint8)

    return canvas, coverage


# --------------------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------------------
def composite_rows(
    images: Sequence[np.ndarray],
    origins: Sequence[tuple[int, int]],
    row_ids: Sequence[Sequence[int]],
    pairs: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """按行合成：每行内横向拼条带，再把条带竖向拼成整图。

    先横后竖是原项目的做法——同一行内位移最可靠，先固定行内几何再拼行，
    接缝只在同一行内出现，能避免竖向接缝穿过整张图。
    """
    if not images:
        raise ValueError("empty tile list")
    h, w = images[0].shape[:2]
    gain = fit_viewport_shading(images, origins, pairs)
    width = int(max(o[0] for o in origins)) + w

    sorted_rows = sorted(row_ids, key=lambda ids: origins[ids[0]][1])
    strips: list[np.ndarray] = []
    starts: list[int] = []
    spans: list[tuple[int, int]] = []

    for ids in sorted_rows:
        ordered = sorted(ids, key=lambda i: origins[i][0])
        left = origins[ordered[0]][0]
        right = origins[ordered[-1]][0] + w
        row_tiles = [
            _apply_gain(images[idx], gain) if gain is not None else images[idx] for idx in ordered
        ]
        row_starts = [origins[idx][0] - left for idx in ordered]
        row_spans = [(0, h)] * len(ordered)
        strip, _ = _join_strips(row_tiles, row_starts, row_spans)
        # 转置成「宽 = 图高」，这样竖向拼接复用同一套横向接缝逻辑。
        # 三维数组必须显式指定轴序：`.T` 会把颜色通道也反转。
        padded = np.zeros((width, h, 3), dtype=np.uint8)
        transposed = np.transpose(strip, (1, 0, 2))
        padded[left:right] = transposed
        strips.append(padded)
        starts.append(origins[ids[0]][1])
        spans.append((left, right))

    v_canvas, v_cov = _join_strips(strips, starts, spans)
    return np.ascontiguousarray(np.transpose(v_canvas, (1, 0, 2))), np.ascontiguousarray(v_cov.T)


__all__ = ["composite_rows", "fit_viewport_shading", "median"]
