
import cv2
import numpy as np

from brickvision.vision.calibration import BoardCalibration


class BoardOrientation:
    """Determines board orientation from starting pieces."""

    @staticmethod
    def _get_brightness(
            board: np.ndarray,
            row: int,
            column: int
    ) -> float:

        size = board.shape[0] // 8

        square = board[
            row * size:(row + 1) * size,
            column * size:(column + 1) * size
        ]

        # Focus on the center of each piece.
        margin = int(size * 0.30)

        center = square[
            margin:size - margin,
            margin:size - margin
        ]

        lab = cv2.cvtColor(
            center,
            cv2.COLOR_BGR2LAB
        )

        return float(np.median(lab[:, :, 0]))

    def score(self, board: np.ndarray) -> float:
        """Score whether cream pieces are at the bottom."""

        top = []
        bottom = []

        for column in range(8):

            top.append(
                self._get_brightness(board, 1, column)
            )

            bottom.append(
                self._get_brightness(board, 6, column)
            )

        return float(
            np.mean(bottom) - np.mean(top)
        )

    def orient(
            self,
            frame: np.ndarray,
            calibration: BoardCalibration
    ) -> BoardCalibration:
        """Select the best of four possible orientations."""

        best_calibration = calibration
        best_score = float("-inf")

        for rotation in range(4):

            corners = np.roll(
                calibration.corners,
                -rotation,
                axis=0
            )

            candidate = BoardCalibration(
                corners,
                calibration.board_size
            )

            corrected = candidate.transform(frame)

            score = self.score(corrected)

            print(
                f"Rotation {rotation * 90}: "
                f"score={score:.2f}"
            )

            if score > best_score:

                best_score = score
                best_calibration = candidate

        return best_calibration
