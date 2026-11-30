
import cv2
import numpy as np

from brickvision.vision.training_dataset import TrainingDataset


class AdaptiveClassifier:
    """Learns square classifications from training data."""

    LABELS = {
        0: ".",
        1: "w",
        2: "b"
    }

    def __init__(self, k: int = 5):

        if k < 1:
            raise ValueError("K must be positive")

        self.k = k

        self._models = {}
        self._means = {}
        self._scales = {}
        self._sample_counts = {}

    def is_trained(self) -> bool:

        return len(self._models) == 2

    def train(
            self,
            dataset: TrainingDataset
    ) -> None:

        self._models.clear()
        self._means.clear()
        self._scales.clear()
        self._sample_counts.clear()

        for square_color in (0, 1):

            features, labels = dataset.get_data(
                square_color
            )

            if len(features) == 0:
                raise ValueError("No training samples")

            if set(labels.tolist()) != {0, 1, 2}:
                raise ValueError(
                    "All three classes must be represented"
                )

            mean = np.mean(features, axis=0)

            scale = np.maximum(
                np.std(features, axis=0),
                0.05
            )

            normalized = (
                    (features - mean) / scale
            ).astype(np.float32)

            model = cv2.ml.KNearest_create()

            model.train(
                normalized,
                cv2.ml.ROW_SAMPLE,
                labels.astype(
                    np.float32
                ).reshape(-1, 1)
            )

            self._models[square_color] = model
            self._means[square_color] = mean
            self._scales[square_color] = scale

            self._sample_counts[square_color] = len(
                features
            )

    def predict(
            self,
            features: np.ndarray,
            square_color: int
    ) -> tuple[str, float]:

        if not self.is_trained():
            raise RuntimeError(
                "Classifier has not been trained"
            )

        normalized = (
                (
                        features - self._means[square_color]
                ) / self._scales[square_color]
        ).astype(np.float32).reshape(1, -1)

        model = self._models[square_color]

        k = min(
            self.k,
            self._sample_counts[square_color]
        )

        _, results, neighbors, distances = (
            model.findNearest(normalized, k)
        )

        prediction = int(results[0][0])

        confidence = float(
            np.mean(neighbors[0] == prediction)
        )

        return self.LABELS[prediction], confidence
