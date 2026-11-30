
import numpy as np


class BoardImage:
    """Represents a perspective-corrected chessboard."""

    FILES = "abcdefgh"

    def __init__(self, image: np.ndarray):

        if image.ndim not in (2, 3):
            raise ValueError("Invalid board image")

        height, width = image.shape[:2]

        if height != width or width == 0 or width % 8 != 0:
            raise ValueError(
                "Board image must be square and divisible by 8"
            )

        self.image = image.copy()
        self.square_size = width // 8

    def get_square(
            self,
            row: int,
            column: int
    ) -> np.ndarray:
        """Return an image of an individual square."""

        if not 0 <= row < 8 or not 0 <= column < 8:
            raise ValueError("Invalid chessboard coordinates")

        size = self.square_size

        return self.image[
            row * size:(row + 1) * size,
            column * size:(column + 1) * size
        ].copy()

    def get_square_by_name(
            self,
            name: str
    ) -> np.ndarray:
        """Retrieve a square using chess notation."""

        if (
                len(name) != 2
                or name[0] not in self.FILES
                or name[1] not in "12345678"
        ):
            raise ValueError(f"Invalid square: {name}")

        column = self.FILES.index(name[0])
        row = 8 - int(name[1])

        return self.get_square(row, column)

    def get_all_squares(self) -> dict:
        """Return all 64 individual square images."""

        squares = {}

        for row in range(8):
            for column in range(8):

                name = self.FILES[column] + str(8 - row)

                squares[name] = self.get_square(
                    row,
                    column
                )

        return squares
