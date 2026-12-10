"""Test helpers: a throwaway MaaPetit root, a replay backend, and a deterministic OCR."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile

TOOL_DIR = Path(__file__).resolve().parents[1]
REPO = TOOL_DIR.parents[1]
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from maapetit_mcp.backend import ReplayBackend  # noqa: E402
from maapetit_mcp.server import build_server, create_app  # noqa: E402
from maapetit_mcp.settings import Settings  # noqa: E402
from maapetit_mcp.vision import OcrHit  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "quest" / "first_day_dinner_720p.jpg"
DATAMINE = REPO / "data" / "CozyGameData"

# What MaaPetit's OCR model reads on the fixture (full frame), so tests do not need the model.
FIXTURE_OCR = [
    ("Loomix Co.", (0, 317, 165, 52), 0.98),
    ("Esc", (21, 3, 49, 23), 1.0),
    ("Alt Show Cursor", (25, 696, 119, 22), 1.0),
    ("Talk to Mobai to start the dinner party", (50, 189, 346, 24), 0.99),
    ("First-Day Dinner", (53, 158, 180, 23), 0.96),
    ("Starcove Backpack", (1124, 63, 142, 17), 1.0),
    ("UID:800649803", (1144, 704, 101, 13), 1.0),
    ("Tab", (1202, 598, 31, 16), 1.0),
]


class FakeOcr:
    """Returns preset hits whose centers fall inside the requested ROI."""

    def __init__(self, hits=FIXTURE_OCR) -> None:
        self.hits = [OcrHit(text, tuple(box), score) for text, box, score in hits]
        self.calls: list[tuple] = []

    def __call__(self, frame, roi=None):
        roi = roi or (0, 0, frame.shape[1], frame.shape[0])
        self.calls.append(tuple(roi))
        x, y, w, h = roi
        return [hit for hit in self.hits
                if x <= hit.box[0] + hit.box[2] / 2 <= x + w and y <= hit.box[1] + hit.box[3] / 2 <= y + h]


def fixture_frame() -> np.ndarray:
    frame = cv2.imread(str(FIXTURE), cv2.IMREAD_COLOR)
    assert frame is not None, FIXTURE
    return frame


def make_root() -> Path:
    """A temp MaaPetit root: real interface/tasks/options/resource, empty debug/config."""
    root = Path(tempfile.mkdtemp(prefix="maapetit-mcp-test-"))
    shutil.copy2(REPO / "interface.json", root / "interface.json")
    shutil.copytree(REPO / "tasks", root / "tasks")
    shutil.copytree(REPO / "options", root / "options")
    try:
        (root / "resource").symlink_to(REPO / "resource", target_is_directory=True)
    except OSError:
        shutil.copytree(REPO / "resource", root / "resource")
    if DATAMINE.is_dir():
        (root / "data").mkdir()
        try:
            (root / "data" / "CozyGameData").symlink_to(DATAMINE, target_is_directory=True)
        except OSError:
            pass
    (root / "debug").mkdir()
    (root / "config").mkdir()
    return root


def make_app(root: Path, frames=None, ocr=None, environ=None, **settings):
    backend = ReplayBackend(frames if frames is not None else [fixture_frame()], source="test")
    app = create_app(
        Settings(root=root, backend="replay", **settings),
        backend_factory=lambda: backend,
        ocr=ocr or FakeOcr(),
        environ=environ if environ is not None else {},
    )
    return app, build_server(app), backend
