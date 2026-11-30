
import numpy as np

from brickvision.vision.board_image import BoardImage
from brickvision.vision.board_recognition import BoardRecognition
from brickvision.vision.motion_detector import MotionDetector
from brickvision.vision.stable_frame_detector import (
    StableFrameDetector
)
from brickvision.controller.game_controller import GameController


class VisionController:
    """Connects physical board recognition with gameplay."""

    def __init__(
            self,
            game_controller: GameController,
            recognition: BoardRecognition
    ):
        self.game_controller = game_controller
        self.recognition = recognition

        self.motion = MotionDetector()

        self.stability = StableFrameDetector(
            required_frames=5,
            minimum_seconds=0.7
        )

        self.latest_result = None

        self.status = "Waiting for board"

    def process_frame(
            self,
            corrected_frame: np.ndarray
    ) -> bool:

        if self.motion.update(corrected_frame):

            self.stability.reset()

            self.status = "Movement detected"

            return False

        board = BoardImage(corrected_frame)

        result = self.recognition.recognize(board)

        self.latest_result = result

        if result.uncertain_squares(0.8):

            self.stability.reset()

            self.status = "Uncertain board recognition"

            return False

        observation = result.get_color_map()

        if not self.stability.update(observation):

            self.status = "Checking board stability"

            return False

        self.status = "Board stable"

        return (
            self.game_controller
            .process_color_observation(observation)
        )

    def reset(self) -> None:

        self.motion.reset()
        self.stability.reset()
        self.latest_result = None
        self.status = "Waiting for board"
