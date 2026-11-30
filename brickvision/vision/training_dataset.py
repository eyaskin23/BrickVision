
import numpy as np

from brickvision.vision.board_image import BoardImage
from brickvision.vision.square_features import SquareFeatures


class TrainingDataset:
    """Creates training samples from the starting position."""

    EMPTY = 0
    WHITE = 1
    BLACK = 2

    def __init__(self):

        self.extractor = SquareFeatures()

        self.features = []
        self.labels = []
        self.square_colors = []

    @staticmethod
    def starting_label(square: str) -> int:

        rank = int(square[1])

        if rank in (1, 2):
            return TrainingDataset.WHITE

        if rank in (7, 8):
            return TrainingDataset.BLACK

        return TrainingDataset.EMPTY

    @staticmethod
    def square_color(square: str) -> int:

        column = "abcdefgh".index(square[0])
        row = 8 - int(square[1])

        # 0 = light square, 1 = dark square.
        return (row + column) % 2

    def add_starting_position(
            self,
            board: BoardImage
    ) -> None:
        """Add labeled examples from a complete board."""

        for name, square in board.get_all_squares().items():

            self.features.append(
                self.extractor.extract(square)
            )

            self.labels.append(
                self.starting_label(name)
            )

            self.square_colors.append(
                self.square_color(name)
            )

    def get_data(
            self,
            square_color: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:

        features = np.asarray(
            self.features,
            dtype=np.float32
        )

        labels = np.asarray(
            self.labels,
            dtype=np.int32
        )

        if square_color is None:
            return features, labels

        colors = np.asarray(self.square_colors)

        mask = colors == square_color

        return features[mask], labels[mask]

    def size(self) -> int:
        return len(self.labels)

    def clear(self) -> None:

        self.features.clear()
        self.labels.clear()
        self.square_colors.clear()

    def class_counts(self) -> dict[str, int]:

        return {
            "empty": self.labels.count(self.EMPTY),
            "white": self.labels.count(self.WHITE),
            "black": self.labels.count(self.BLACK)
        }
