
import cv2
import platform
import numpy as np


class Camera:
    """Manages access to a physical camera."""

    def __init__(
            self,
            index: int = 0,
            width: int = 1280,
            height: int = 720
    ):
        self.index = index
        self.width = width
        self.height = height
        self._capture = None

    def open(self) -> None:
        """Open the selected camera."""

        if self.is_open():
            return

        backend = (
            cv2.CAP_AVFOUNDATION
            if platform.system() == "Darwin"
            else cv2.CAP_ANY
        )

        self._capture = cv2.VideoCapture(
            self.index,
            backend
        )

        if not self._capture.isOpened():
            self.close()
            raise RuntimeError(
                f"Unable to open camera {self.index}"
            )

        self._capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.width
        )

        self._capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.height
        )

    def is_open(self) -> bool:
        """Return whether the camera is open."""

        return (
                self._capture is not None
                and self._capture.isOpened()
        )

    def read(self) -> np.ndarray:
        """Capture and return a single image."""

        if not self.is_open():
            raise RuntimeError("Camera is not open")

        success, frame = self._capture.read()

        if not success or frame is None:
            raise RuntimeError(
                "Unable to capture camera frame"
            )

        return frame

    def close(self) -> None:
        """Release camera resources."""

        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
