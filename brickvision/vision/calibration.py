
import json
from pathlib import Path

import cv2
import numpy as np


class BoardCalibration:
    """Stores board corners and corrects perspective."""

    def __init__(
            self,
            corners: list,
            board_size: int = 640
    ):
        if board_size <= 0 or board_size % 8 != 0:
            raise ValueError(
                "Board size must be a positive multiple of 8"
            )

        self.corners = np.asarray(
            corners,
            dtype=np.float32
        )

        if self.corners.shape != (4, 2):
            raise ValueError(
                "Exactly four corners are required"
            )

        if not np.isfinite(self.corners).all():
            raise ValueError("Invalid corner coordinates")

        if not cv2.isContourConvex(self.corners):
            raise ValueError(
                "Corners must form a convex quadrilateral"
            )

        if cv2.contourArea(self.corners) < 1:
            raise ValueError("Board area is too small")

        self.board_size = board_size
        self._matrix = self._create_matrix()

    def _create_matrix(self) -> np.ndarray:
        """Calculate the perspective transformation."""

        end = self.board_size - 1

        destination = np.array(
            [
                [0, 0],
                [end, 0],
                [end, end],
                [0, end]
            ],
            dtype=np.float32
        )

        return cv2.getPerspectiveTransform(
            self.corners,
            destination
        )

    def transform(self, frame: np.ndarray) -> np.ndarray:
        """Convert a camera image into an overhead board."""

        return cv2.warpPerspective(
            frame,
            self._matrix,
            (self.board_size, self.board_size)
        )

    def save(self, filename: str) -> None:
        """Save calibration settings as JSON."""

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "corners": self.corners.tolist(),
            "board_size": self.board_size
        }

        with path.open("w") as file:
            json.dump(data, file, indent=4)

    @classmethod
    def load(cls, filename: str):
        """Load a previously saved calibration."""

        with Path(filename).open("r") as file:
            data = json.load(file)

        return cls(
            corners=data["corners"],
            board_size=data["board_size"]
        )
