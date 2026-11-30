
import cv2
import numpy as np


class MotionDetector:
    """Detects significant movement between board images."""

    def __init__(
            self,
            pixel_threshold: int = 20,
            motion_threshold: float = 0.008
    ):
        self.pixel_threshold = pixel_threshold
        self.motion_threshold = motion_threshold

        self._previous_frame = None
        self.motion_score = 0.0

    def update(self, frame: np.ndarray) -> bool:
        """Return True when significant motion is detected."""

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        if self._previous_frame is None:

            self._previous_frame = gray

            return True

        difference = cv2.absdiff(
            self._previous_frame,
            gray
        )

        _, mask = cv2.threshold(
            difference,
            self.pixel_threshold,
            255,
            cv2.THRESH_BINARY
        )

        self.motion_score = float(
            np.count_nonzero(mask) / mask.size
        )

        self._previous_frame = gray

        return self.motion_score >= self.motion_threshold

    def reset(self) -> None:

        self._previous_frame = None
        self.motion_score = 0.0
