"""Player position. Minimap localization is a later phase; this is the interface it will fill."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class PositionProvider(Protocol):
    def locate(self, frame: np.ndarray) -> dict: ...


class UnavailablePosition:
    """Stand-in until minimap localization lands. Same result shape the real provider will return."""

    def locate(self, frame: np.ndarray | None) -> dict:
        return {
            "available": False,
            "x": None,
            "y": None,
            "heading_deg": None,
            "map": None,
            "confidence": 0.0,
            "source": None,
            "reason": "Minimap localization is not implemented yet (planned next phase).",
        }
