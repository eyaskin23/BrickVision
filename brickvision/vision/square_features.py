
import cv2
import numpy as np


class SquareFeatures:
    """Extracts visual features from a chess square."""

    def __init__(self, image_size: int = 64):

        if image_size < 16:
            raise ValueError("Image size is too small")

        self.image_size = image_size

    def extract(self, square: np.ndarray) -> np.ndarray:

        if square is None or square.size == 0:
            raise ValueError("Empty square image")

        image = cv2.resize(
            square,
            (self.image_size, self.image_size)
        )

        lab = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2LAB
        ).astype(np.float32)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        size = self.image_size
        margin = int(size * 0.20)

        center = lab[
            margin:size - margin,
            margin:size - margin
        ]

        center_gray = gray[
            margin:size - margin,
            margin:size - margin
        ]

        features = []

        # Average center color.
        features.extend(
            np.mean(center, axis=(0, 1)) / 255.0
        )

        # Variation in center color.
        features.extend(
            np.std(center, axis=(0, 1)) / 255.0
        )

        # Brightness distribution.
        features.extend(
            np.percentile(
                center[:, :, 0],
                [10, 25, 50, 75, 90]
            ) / 255.0
        )

        # Difference between center and outer region.
        outer_mask = np.ones(
            (size, size),
            dtype=bool
        )

        outer_mask[
            margin:size - margin,
            margin:size - margin
        ] = False

        outer = lab[outer_mask]

        center_mean = np.mean(
            center,
            axis=(0, 1)
        )

        outer_mean = np.mean(
            outer,
            axis=0
        )

        features.extend(
            (center_mean - outer_mean) / 255.0
        )

        # Edge density.
        blurred = cv2.GaussianBlur(
            center_gray,
            (3, 3),
            0
        )

        edges = cv2.Canny(
            blurred,
            30,
            90
        )

        features.append(
            np.count_nonzero(edges) / edges.size
        )

        # Texture variation.
        texture = cv2.Laplacian(
            center_gray,
            cv2.CV_32F
        ).var()

        features.append(
            np.log1p(texture) / 12.0
        )

        return np.asarray(
            features,
            dtype=np.float32
        )
