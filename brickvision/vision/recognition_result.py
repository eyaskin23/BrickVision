
from dataclasses import dataclass


@dataclass(frozen=True)
class SquarePrediction:
    """Classification of a single chess square."""

    square: str
    label: str
    confidence: float

    @property
    def occupied(self) -> bool:

        return self.label != "."


@dataclass
class RecognitionResult:
    """Recognition results for an entire chessboard."""

    predictions: dict[str, SquarePrediction]

    def get_occupancy(self) -> dict[str, bool]:

        return {
            name: prediction.occupied
            for name, prediction
            in self.predictions.items()
        }

    def get_color_map(self) -> dict[str, str]:

        return {
            name: prediction.label
            for name, prediction
            in self.predictions.items()
        }

    def count_white(self) -> int:

        return sum(
            prediction.label == "w"
            for prediction
            in self.predictions.values()
        )

    def count_black(self) -> int:

        return sum(
            prediction.label == "b"
            for prediction
            in self.predictions.values()
        )

    def count_empty(self) -> int:

        return sum(
            prediction.label == "."
            for prediction
            in self.predictions.values()
        )

    def average_confidence(self) -> float:

        if not self.predictions:
            return 0.0

        return sum(
            prediction.confidence
            for prediction
            in self.predictions.values()
        ) / len(self.predictions)

    def uncertain_squares(
            self,
            threshold: float = 0.8
    ) -> list[str]:

        return [
            name
            for name, prediction
            in self.predictions.items()
            if prediction.confidence < threshold
        ]
