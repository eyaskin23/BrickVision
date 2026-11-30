
import cv2
import numpy as np

from brickvision.vision.board_image import BoardImage


class DetectionView:
    """Displays piece detection results."""

    @staticmethod
    def render(
            board: BoardImage,
            occupancy: dict[str, bool]
    ) -> np.ndarray:

        image = board.image.copy()
        size = board.square_size

        for row in range(8):

            for column in range(8):

                name = (
                        BoardImage.FILES[column]
                        + str(8 - row)
                )

                occupied = occupancy[name]

                x = column * size
                y = row * size

                color = (
                    (0, 255, 0)
                    if occupied
                    else (0, 0, 255)
                )

                cv2.rectangle(
                    image,
                    (x, y),
                    (x + size - 1, y + size - 1),
                    color,
                    2
                )

                cv2.putText(
                    image,
                    name,
                    (x + 5, y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1
                )

                if occupied:

                    cv2.circle(
                        image,
                        (
                            x + size // 2,
                            y + size // 2
                        ),
                        12,
                        color,
                        2
                    )

        return image
