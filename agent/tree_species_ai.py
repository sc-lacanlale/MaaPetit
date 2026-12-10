"""可选外置 3D 树种 ONNX 检测器（近身树干漏检兜底，零新增依赖）。

复用 MaaFramework 自带的 `maafw/onnxruntime_maa.dll`（经 `ort_ctypes`，失败时自动退回
`cv2.dnn`），通过内存字节加载以兼容含中文的 Windows 安装路径。模型默认不随 Git 仓库打包，
仅当用户在 `cache/models/tree_species.onnx`（或环境变量 `MAAPETIT_TREE_SPECIES_MODEL` /
`resource/model/tree/tree_species.onnx`）放置权重时自动启用；未放置时零开销跳过。
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading

import cv2
import numpy as np

from daily.runtime import RESOURCE, ROOT
from ort_ctypes import OrtCtypesSession, create_ort_session
from woodcutting_vision import TrunkCandidate

_LOG = logging.getLogger(__name__)

ENV_TREE_SPECIES_MODEL = "MAAPETIT_TREE_SPECIES_MODEL"
DEFAULT_TREE_MODEL_REL = Path("cache") / "models" / "tree_species.onnx"
RESOURCE_TREE_MODEL_PATH = RESOURCE / "model" / "tree" / "tree_species.onnx"

# 按 tree_species_v3 YOLOv8 导出类别索引固定顺序（0..12）。
TREE_SPECIES_CLASSES: tuple[str, ...] = (
    "houmianbaoshu",
    "huoyanshu",
    "lishu",
    "longxueshu",
    "mangguoshu",
    "niuyouguoshu",
    "pingguoshu",
    "shanshu",
    "taohuashu",
    "xianrenzhang",
    "yingkesong",
    "yinxingshu",
    "zhuzi",
)
FRUIT_SPECIES_CLASSES: frozenset[str] = frozenset({
    "lishu",
    "mangguoshu",
    "niuyouguoshu",
    "pingguoshu",
})

DEFAULT_INPUT_SIZE = 800
# 经实机雪地农田/郁金香花田/夜间暗岩负样本标定：0.65 可挡掉全部 0.39–0.56 误报且保留真树命中。
DEFAULT_CONF_THRESHOLD = 0.65
DEFAULT_IOU_NMS = 0.45


@dataclass(frozen=True)
class TreeSpeciesDetection:
    """单棵 3D 树种检测结果（已还原到原始截图像素坐标系）。"""

    species: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    cx: float
    cy: float
    base_y: float
    offset_x_norm: float
    is_fruit: bool


def resolve_tree_species_model_path(
    *,
    model_path: Path | str | None = None,
    cache_root: Path | str | None = None,
) -> Path:
    """按优先级解析可选树种模型路径（不保证文件存在）。"""
    if model_path is not None and str(model_path).strip():
        return Path(model_path)
    # 显式传入 cache_root（如离线测试隔离目录）时不再读取全局环境变量，避免宿主机配置串入测试。
    if cache_root is not None:
        root = Path(cache_root)
        base = root.parent if root.name == "islands" else root
        return base / "models" / "tree_species.onnx"
    env_raw = os.environ.get(ENV_TREE_SPECIES_MODEL, "").strip()
    if env_raw:
        return Path(env_raw)
    default_cache = ROOT / DEFAULT_TREE_MODEL_REL
    if default_cache.is_file():
        return default_cache
    if RESOURCE_TREE_MODEL_PATH.is_file():
        return RESOURCE_TREE_MODEL_PATH
    return default_cache


def _load_onnx_net(model_path: Path, *, prefer_ort: bool = True):
    """从内存字节加载 ONNX 网络（兼容中文路径；损坏或不可用时记警告并返回 None）。"""
    if not model_path.is_file():
        return None
    try:
        raw = model_path.read_bytes()
    except OSError as exc:
        _LOG.warning("读取可选树种模型失败 (%s): %s", model_path, exc)
        return None
    if not raw:
        return None
    if prefer_ort:
        ort_sess = create_ort_session(raw)
        if ort_sess is not None:
            return ort_sess
    if not hasattr(cv2, "dnn") or not hasattr(cv2.dnn, "readNetFromONNX"):
        return None
    try:
        net = cv2.dnn.readNetFromONNX(raw)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net
    except cv2.error as exc:
        _LOG.warning("cv2.dnn 加载可选树种模型失败 (%s): %s", model_path, exc)
        return None


def _letterbox_square(bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    h, w = bgr.shape[:2]
    scale = min(size / max(1, w), size / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def passes_foreground_guardrails(det: TreeSpeciesDetection, frame_w: int, frame_h: int) -> bool:
    """过滤远景顶边小树梢、细条碎片、异常满屏误报与远离接近走廊的侧边背景树。"""
    if frame_w <= 0 or frame_h <= 0:
        return False
    bx, by, bw, bh = det.bbox
    if bw <= 0 or bh <= 0:
        return False
    w_ratio = bw / float(frame_w)
    h_ratio = bh / float(frame_h)
    y2_ratio = (by + bh) / float(frame_h)
    area_ratio = (bw * bh) / float(frame_w * frame_h)
    is_full = frame_w >= 960 and frame_h >= 540
    # 实机标定：顶边远景树梢（y2<15% 或 bh<12%）不可直接挥斧；满屏巨框（>80%）属暗部误报。
    if w_ratio < 0.04 or h_ratio < 0.12 or y2_ratio < 0.15:
        return False
    max_area = 0.80 if is_full else 0.90
    if area_ratio > max_area:
        return False
    if is_full and abs(det.offset_x_norm) > 0.80:
        return False
    return True


def decode_yolo_tree_output(
    raw_output: np.ndarray,
    *,
    frame_w: int,
    frame_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    iou_nms: float = DEFAULT_IOU_NMS,
    class_names: tuple[str, ...] = TREE_SPECIES_CLASSES,
) -> list[TreeSpeciesDetection]:
    """将 YOLOv8 `(1, 4+C, N)` 输出解码并经 NMS 映射回原图像素框。"""
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2 or min(out.shape) < 1 or max(out.shape) < 5:
        return []
    expected_cols = 4 + len(class_names)
    if out.shape[1] == expected_cols and out.shape[0] != expected_cols:
        pass
    elif out.shape[0] == expected_cols:
        out = out.T  # (N, 4 + num_classes)，含方阵情形优先按 YOLOv8 (4+C, N) 布局转置
    elif out.shape[0] < out.shape[1]:
        out = out.T  # 兼容非标准类别数导出
    num_cls = out.shape[1] - 4
    if out.shape[1] < 5 or num_cls <= 0 or scale <= 0.0 or frame_w <= 0 or frame_h <= 0:
        return []

    scores = out[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(scores.shape[0]), cls_ids]
    keep = confs >= float(conf_threshold)
    if not np.any(keep):
        return []

    boxes = out[keep, :4]
    cls_ids = cls_ids[keep]
    confs = confs[keep]

    cx = (boxes[:, 0] - pad_x) / scale
    cy = (boxes[:, 1] - pad_y) / scale
    bw = boxes[:, 2] / scale
    bh = boxes[:, 3] / scale
    rx1 = cx - bw * 0.5
    ry1 = cy - bh * 0.5
    rx2 = cx + bw * 0.5
    ry2 = cy + bh * 0.5
    in_frame = (rx2 > 0.0) & (ry2 > 0.0) & (rx1 < float(frame_w)) & (ry1 < float(frame_h))
    if not np.any(in_frame):
        return []
    rx1, ry1, rx2, ry2 = rx1[in_frame], ry1[in_frame], rx2[in_frame], ry2[in_frame]
    cls_ids, confs = cls_ids[in_frame], confs[in_frame]

    x1 = np.clip(rx1, 0.0, float(frame_w - 1))
    y1 = np.clip(ry1, 0.0, float(frame_h - 1))
    x2 = np.clip(rx2, 1.0, float(frame_w))
    y2 = np.clip(ry2, 1.0, float(frame_h))

    nms_boxes = np.stack([x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), float(conf_threshold), float(iou_nms))
    if len(idxs) == 0:
        return []

    dets: list[TreeSpeciesDetection] = []
    half_w = max(1.0, frame_w * 0.5)
    for idx in np.asarray(idxs).reshape(-1):
        i = int(idx)
        ix1 = max(0, min(frame_w - 1, int(round(float(x1[i])))))
        iy1 = max(0, min(frame_h - 1, int(round(float(y1[i])))))
        ix2 = max(ix1 + 1, min(frame_w, int(round(float(x2[i])))))
        iy2 = max(iy1 + 1, min(frame_h, int(round(float(y2[i])))))
        b_w = ix2 - ix1
        b_h = iy2 - iy1
        cid = int(cls_ids[i])
        species = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
        det_cx = ix1 + b_w * 0.5
        det_cy = iy1 + b_h * 0.5
        off_x = max(-1.0, min(1.0, (det_cx - half_w) / half_w))
        dets.append(
            TreeSpeciesDetection(
                species=species,
                confidence=round(float(confs[i]), 4),
                bbox=(ix1, iy1, b_w, b_h),
                cx=round(det_cx, 2),
                cy=round(det_cy, 2),
                base_y=round(float(iy2), 2),
                offset_x_norm=round(off_x, 4),
                is_fruit=(species in FRUIT_SPECIES_CLASSES),
            )
        )
    dets.sort(key=lambda d: d.confidence, reverse=True)
    return dets


def _narrow_trunk_feedback_box(det: TreeSpeciesDetection, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """将整树宽框收敛为核心树干窄带，避免 `detect_chop_hit_feedback` 砍痕/晃动分母被宽树冠稀释。"""
    bx, by, bw, bh = det.bbox
    if bw <= frame_w * 0.22 and (bw / max(1.0, float(bh))) <= 0.75:
        return det.bbox
    tw = min(bw, max(32, int(round(min(bw * 0.30, frame_w * 0.14)))))
    tx = max(0, min(max(0, frame_w - tw), int(round(det.cx - tw * 0.5))))
    ty = min(max(0, frame_h - 1), by + int(round(bh * 0.25)))
    th = max(1, min(frame_h - ty, by + bh - ty))
    return (tx, ty, tw, th)


def select_trunk_candidate(
    detections: list[TreeSpeciesDetection],
    frame_w: int,
    frame_h: int,
) -> TrunkCandidate | None:
    """从通过护栏的树种框中选出最靠近画面中线的前景目标并转为 `TrunkCandidate`。"""
    best_det: TreeSpeciesDetection | None = None
    best_rank = -1.0
    fh = max(1.0, float(frame_h))
    for det in detections:
        if not passes_foreground_guardrails(det, frame_w, frame_h):
            continue
        _, _, _, bh = det.bbox
        rank = det.confidence * max(0.35, 1.0 - 0.65 * abs(det.offset_x_norm)) * min(1.3, 0.7 + bh / fh)
        if rank > best_rank:
            best_rank = rank
            best_det = det
    if best_det is None:
        return None
    _, _, bw, bh = best_det.bbox
    return TrunkCandidate(
        cx=best_det.cx,
        cy=best_det.cy,
        base_y=best_det.base_y,
        width=float(bw),
        height=float(bh),
        score=best_det.confidence,
        offset_x_norm=best_det.offset_x_norm,
        kind=f"onnx:{best_det.species}",
        bbox=_narrow_trunk_feedback_box(best_det, frame_w, frame_h),
    )


class TreeSpeciesDetectorAI:
    """线程安全的可选 YOLOv8 3D 树种检测器（ORT CPU 优先，`cv2.dnn` 兜底）。"""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        cache_root: Path | str | None = None,
        input_size: int = DEFAULT_INPUT_SIZE,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_nms: float = DEFAULT_IOU_NMS,
        prefer_ort: bool = True,
    ) -> None:
        self.model_path = resolve_tree_species_model_path(model_path=model_path, cache_root=cache_root)
        self.input_size = max(64, int(input_size))
        self.conf_threshold = float(conf_threshold)
        self.iou_nms = float(iou_nms)
        self._lock = threading.Lock()
        self._net = _load_onnx_net(self.model_path, prefer_ort=prefer_ort)

    @property
    def ready(self) -> bool:
        return self._net is not None

    @property
    def backend(self) -> str:
        net = self._net
        if net is None:
            return "none"
        return "onnxruntime" if isinstance(net, OrtCtypesSession) else "opencv_dnn"

    def close(self) -> None:
        with self._lock:
            net = self._net
            self._net = None
        if isinstance(net, OrtCtypesSession):
            net.close()

    def detect(
        self,
        frame: np.ndarray | None,
        *,
        conf_threshold: float | None = None,
        apply_guardrails: bool = True,
    ) -> list[TreeSpeciesDetection]:
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0 or frame.shape[2] not in (3, 4):
            return []
        bgr = frame[:, :, :3] if frame.shape[2] == 4 else frame
        fh, fw = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = _letterbox_square(bgr, self.input_size)
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False
        )
        with self._lock:
            net = self._net
            if net is None:
                return []
            try:
                if hasattr(net, "run"):
                    out = net.run(blob)
                else:
                    net.setInput(blob)
                    out = net.forward()
            except Exception as exc:
                _LOG.warning("可选树种模型推理失败 (%s): %s", self.model_path, exc)
                return []
        thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        dets = decode_yolo_tree_output(
            out,
            frame_w=fw,
            frame_h=fh,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_threshold=thr,
            iou_nms=self.iou_nms,
        )
        if not apply_guardrails:
            return dets
        return [d for d in dets if passes_foreground_guardrails(d, fw, fh)]

    def detect_trunk_candidate(
        self,
        frame: np.ndarray | None,
        *,
        conf_threshold: float | None = None,
    ) -> TrunkCandidate | None:
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0 or frame.shape[2] not in (3, 4):
            return None
        fh, fw = frame.shape[:2]
        dets = self.detect(frame, conf_threshold=conf_threshold, apply_guardrails=False)
        return select_trunk_candidate(dets, fw, fh)
