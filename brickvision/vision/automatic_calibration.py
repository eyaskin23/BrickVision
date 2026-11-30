
import cv2
import numpy as np

from brickvision.vision.calibration import BoardCalibration


class AutomaticCalibration:
    """Automatically detects and calibrates a chessboard."""

    def __init__(
            self,
            board_size: int = 640,
            required_frames: int = 5,
            tolerance: float = 5.0
    ):
        self.board_size = board_size
        self.required_frames = required_frames
        self.tolerance = tolerance

        self.pattern_size = (7, 7)

        self._previous_corners = None
        self._stable_frames = 0

    @property
    def stable_frames(self) -> int:
        return self._stable_frames


    def detect_intersections(
            self,
            frame: np.ndarray
    ) -> np.ndarray | None:
        """Detect the chessboard's internal intersections."""

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Improve local contrast.
        clahe = cv2.createCLAHE(
            clipLimit=2.5,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        blurred = cv2.GaussianBlur(
            enhanced,
            (3, 3),
            0
        )

        images = [
            gray,
            enhanced,
            blurred
        ]

        for image in images:

            found, corners = cv2.findChessboardCornersSB(
                image,
                self.pattern_size,
                flags=(
                        cv2.CALIB_CB_NORMALIZE_IMAGE
                        | cv2.CALIB_CB_EXHAUSTIVE
                        | cv2.CALIB_CB_ACCURACY
                )
            )

            if found and corners is not None:

                return np.asarray(
                    corners,
                    dtype=np.float32
                ).reshape(49, 2)

        for image in images:

            found, corners = cv2.findChessboardCorners(
                image,
                self.pattern_size,
                flags=(
                        cv2.CALIB_CB_ADAPTIVE_THRESH
                        | cv2.CALIB_CB_NORMALIZE_IMAGE
                )
            )

            if found and corners is not None:

                criteria = (
                    cv2.TERM_CRITERIA_EPS
                    | cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.001
                )

                corners = cv2.cornerSubPix(
                    image,
                    corners,
                    (5, 5),
                    (-1, -1),
                    criteria
                )

                return np.asarray(
                    corners,
                    dtype=np.float32
                ).reshape(49, 2)

        return None


    def calculate_outer_corners(
            self,
            intersections: np.ndarray
    ) -> np.ndarray:
        """Calculate the outer corners from the internal grid."""

        if intersections.shape != (49, 2):
            raise ValueError(
                "Expected 49 internal intersections"
            )

        ideal_grid = np.array(
            [
                [column, row]
                for row in range(1, 8)
                for column in range(1, 8)
            ],
            dtype=np.float32
        )

        matrix, _ = cv2.findHomography(
            ideal_grid,
            intersections,
            0
        )

        if matrix is None:
            raise ValueError(
                "Unable to calculate board transformation"
            )

        outer_grid = np.array(
            [
                [0, 0],
                [8, 0],
                [8, 8],
                [0, 8]
            ],
            dtype=np.float32
        ).reshape(-1, 1, 2)

        outer_corners = cv2.perspectiveTransform(
            outer_grid,
            matrix
        )

        return outer_corners.reshape(4, 2)

    @staticmethod
    def order_corners(
            corners: np.ndarray
    ) -> np.ndarray:
        """Order corners clockwise from the image's top-left."""

        center = np.mean(corners, axis=0)

        angles = np.arctan2(
            corners[:, 1] - center[1],
            corners[:, 0] - center[0]
        )

        ordered = corners[np.argsort(angles)]

        top_left = np.argmin(
            ordered[:, 0] + ordered[:, 1]
        )

        return np.roll(
            ordered,
            -top_left,
            axis=0
        ).astype(np.float32)


    def detect(
            self,
            frame: np.ndarray
    ) -> np.ndarray | None:
        """Detect a board with or without starting pieces."""

        # First, try detecting the central empty ranks.
        partial = self.detect_partial_intersections(
            frame
        )

        if partial is not None:

            try:

                corners = (
                    self.calculate_partial_outer_corners(
                        partial
                    )
                )

                corners = self.order_corners(corners)

                if self._validate_corners(
                        corners,
                        frame
                ):
                    return corners

            except ValueError:
                pass

        # Fall back to full-board detection.
        intersections = self.detect_intersections(
            frame
        )

        if intersections is None:
            return None

        try:

            corners = self.calculate_outer_corners(
                intersections
            )

            corners = self.order_corners(corners)

            if self._validate_corners(corners, frame):
                return corners

        except ValueError:
            pass

        return None


    def update(
            self,
            frame: np.ndarray
    ) -> BoardCalibration | None:
        """Return a calibration once detection is stable."""

        corners = self.detect(frame)

        if corners is None:
            self.reset()
            return None

        if self._previous_corners is None:

            self._previous_corners = corners
            self._stable_frames = 1

        else:

            distances = np.linalg.norm(
                corners - self._previous_corners,
                axis=1
            )

            movement = np.max(distances)

            if movement <= self.tolerance:

                self._stable_frames += 1

            else:

                self._stable_frames = 1

            self._previous_corners = corners

        if self._stable_frames >= self.required_frames:

            return BoardCalibration(
                corners=corners,
                board_size=self.board_size
            )

        return None

    def reset(self) -> None:
        """Reset the automatic detection process."""

        self._previous_corners = None
        self._stable_frames = 0


    def detect_partial_intersections(
            self,
            frame: np.ndarray
    ) -> np.ndarray | None:
        """Detect intersections in the four empty middle ranks."""

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Reduce image size for faster detection.
        scale = min(
            1.0,
            1000 / max(gray.shape)
        )

        resized = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

        enhanced = cv2.createCLAHE(
            clipLimit=2.5,
            tileGridSize=(8, 8)
        ).apply(resized)

        for image in (resized, enhanced):

            found, corners = cv2.findChessboardCorners(
                image,
                (7, 3),
                flags=(
                        cv2.CALIB_CB_ADAPTIVE_THRESH
                        | cv2.CALIB_CB_NORMALIZE_IMAGE
                )
            )

            if not found or corners is None:
                continue

            # Restore original image coordinates.
            corners = (
                    corners.astype(np.float32) / scale
            )

            criteria = (
                cv2.TERM_CRITERIA_EPS
                | cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001
            )

            corners = cv2.cornerSubPix(
                gray,
                corners,
                (5, 5),
                (-1, -1),
                criteria
            )

            return corners.reshape(21, 2)

        return None


    def calculate_partial_outer_corners(
            self,
            intersections: np.ndarray
    ) -> np.ndarray:
        """Extrapolate the complete board from its central grid."""

        if intersections.shape != (21, 2):
            raise ValueError(
                "Expected 21 internal intersections"
            )

        ideal_grid = np.array(
            [
                [column, row]
                for row in range(3, 6)
                for column in range(1, 8)
            ],
            dtype=np.float32
        )

        matrix, _ = cv2.findHomography(
            ideal_grid,
            intersections,
            0
        )

        if matrix is None:
            raise ValueError(
                "Unable to calculate partial homography"
            )

        # Verify that the detected points form a
        # consistent perspective-transformed grid.
        projected = cv2.perspectiveTransform(
            ideal_grid.reshape(-1, 1, 2),
            matrix
        ).reshape(-1, 2)

        errors = np.linalg.norm(
            projected - intersections,
            axis=1
        )

        reprojection_error = float(
            np.sqrt(np.mean(errors ** 2))
        )

        grid = intersections.reshape(3, 7, 2)

        square_width = np.median(
            np.linalg.norm(
                np.diff(grid, axis=1),
                axis=2
            )
        )

        if (
                not np.isfinite(reprojection_error)
                or square_width <= 0
                or reprojection_error > square_width * 0.05
        ):
            raise ValueError(
                "Detected grid is inconsistent"
            )

        outer_grid = np.array(
            [
                [0, 0],
                [8, 0],
                [8, 8],
                [0, 8]
            ],
            dtype=np.float32
        ).reshape(-1, 1, 2)

        outer_corners = cv2.perspectiveTransform(
            outer_grid,
            matrix
        )

        return outer_corners.reshape(4, 2)


    @staticmethod
    def _validate_corners(
            corners: np.ndarray,
            frame: np.ndarray
    ) -> bool:
        """Reject geometrically invalid board boundaries."""

        if corners.shape != (4, 2):
            return False

        if not np.isfinite(corners).all():
            return False

        if not cv2.isContourConvex(corners):
            return False

        height, width = frame.shape[:2]

        if (
                np.any(corners[:, 0] < 0)
                or np.any(corners[:, 0] >= width)
                or np.any(corners[:, 1] < 0)
                or np.any(corners[:, 1] >= height)
        ):
            return False

        area = cv2.contourArea(corners)

        if area < height * width * 0.05:
            return False

        edges = np.linalg.norm(
            np.roll(corners, -1, axis=0) - corners,
            axis=1
        )

        if np.min(edges) <= 0:
            return False

        # Reject excessively distorted quadrilaterals.
        if np.max(edges) / np.min(edges) > 3:
            return False

        return True
