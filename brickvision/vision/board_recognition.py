
from brickvision.vision.board_image import BoardImage
from brickvision.vision.square_features import SquareFeatures

from brickvision.vision.training_dataset import (
    TrainingDataset
)

from brickvision.vision.adaptive_classifier import (
    AdaptiveClassifier
)

from brickvision.vision.recognition_result import (
    RecognitionResult,
    SquarePrediction
)


class BoardRecognition:
    """Coordinates training and recognition."""

    def __init__(self):

        self.extractor = SquareFeatures()
        self.dataset = TrainingDataset()
        self.classifier = AdaptiveClassifier(k=5)

    def is_trained(self) -> bool:

        return self.classifier.is_trained()

    def add_training_frame(
            self,
            board: BoardImage
    ) -> None:

        self.dataset.add_starting_position(board)

    def train(self) -> None:

        self.classifier.train(self.dataset)

    def train_from_starting_position(
            self,
            board: BoardImage
    ) -> None:

        self.dataset.clear()

        self.add_training_frame(board)

        self.train()

    def recognize(
            self,
            board: BoardImage
    ) -> RecognitionResult:

        if not self.is_trained():
            raise RuntimeError(
                "Train recognition before using it"
            )

        predictions = {}

        for name, square in board.get_all_squares().items():

            features = self.extractor.extract(square)

            square_color = (
                TrainingDataset.square_color(name)
            )

            label, confidence = (
                self.classifier.predict(
                    features,
                    square_color
                )
            )

            predictions[name] = SquarePrediction(
                square=name,
                label=label,
                confidence=confidence
            )

        return RecognitionResult(predictions)

    def reset(self) -> None:

        self.dataset.clear()
        self.classifier = AdaptiveClassifier(k=5)
