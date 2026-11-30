
import cv2
import numpy as np

from brickvision.vision.board_image import BoardImage


class LegoPieceDetector:
    """Detects occupied squares on a LEGO chessboard."""

    def __init__(
            self,
            edge_threshold: float = 0.035,
            difference_threshold: float = 15.0,
            margin: float = 0.15
    ):
        self.edge_threshold = edge_threshold
        self.difference_threshold = difference_threshold
        self.margin = margin

        self._reference_board = None

    def set_reference(self, board: BoardImage) -> None:
        """Store an image of the completely empty board."""

        self._reference_board = BoardImage(board.image)

    def has_reference(self) -> bool:
        """Check whether an empty reference is available."""

        return self._reference_board is not None

    def _crop_center(
            self,
            square: np.ndarray
    ) -> np.ndarray:
        """Remove square borders to reduce false detections."""

        height, width = square.shape[:2]

        margin_y = int(height * self.margin)
        margin_x = int(width * self.margin)

        return square[
            margin_y:height - margin_y,
            margin_x:width - margin_x
        ]

    def _grayscale(
            self,
            image: np.ndarray
    ) -> np.ndarray:

        if image.ndim == 2:
            return image

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    def edge_density(
            self,
            square: np.ndarray
    ) -> float:
        """Calculate the proportion of edge pixels."""

        center = self._crop_center(square)

        gray = self._grayscale(center)

        blurred = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        edges = cv2.Canny(
            blurred,
            40,
            100
        )

        return float(
            np.count_nonzero(edges) / edges.size
        )

    def background_difference(
            self,
            square: np.ndarray,
            reference: np.ndarray
    ) -> float:
        """Measure how different a square is from its reference."""

        current = self._crop_center(square)
        empty = self._crop_center(reference)

        difference = cv2.absdiff(current, empty)

        return float(np.mean(difference))

    def detect_square(
            self,
            square: np.ndarray,
            reference: np.ndarray = None
    ) -> bool:
        """Determine whether a square contains a piece."""

        density = self.edge_density(square)

        if reference is None:
            return density >= self.edge_threshold

        difference = self.background_difference(
            square,
            reference
        )

        return (
                density >= self.edge_threshold
                and difference >= self.difference_threshold
        )

    def detect_board(
            self,
            board: BoardImage
    ) -> dict[str, bool]:
        """Return the occupancy of all 64 squares."""

        results = {}

        for name, square in board.get_all_squares().items():

            reference = None

            if self.has_reference():

                reference = (
                    self._reference_board
                    .get_square_by_name(name)
                )

            results[name] = self.detect_square(
                square,
                reference
            )

        return results

    def count_pieces(
            self,
            board: BoardImage
    ) -> int:
        """Return the number of occupied squares."""

        return sum(
            self.detect_board(board).values()
        )
