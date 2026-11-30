
from brickvision.model.board_state import BoardState
from brickvision.model.move_validator import MoveValidator


class MoveDetector:
    """Infers legal moves from observed board positions."""

    @staticmethod
    def _validate_observation(observation: dict) -> None:

        expected_squares = {
            file + rank
            for file in "abcdefgh"
            for rank in "12345678"
        }

        if set(observation) != expected_squares:
            raise ValueError(
                "Observation must contain all 64 squares"
            )

    def detect_moves(
            self,
            board: BoardState,
            observation: dict[str, bool]
    ) -> list[str]:

        self._validate_observation(observation)

        if observation == board.get_occupancy():
            return []

        candidates = []

        for move in board.get_legal_moves():

            simulated = MoveValidator.simulate_move(
                board,
                move
            )

            expected = simulated.get_occupancy()

            if expected == observation:
                candidates.append(move)

        return candidates

    def detect_color_moves(
            self,
            board: BoardState,
            observation: dict[str, str]
    ) -> list[str]:

        self._validate_observation(observation)

        if observation == board.get_color_map():
            return []

        candidates = []

        for move in board.get_legal_moves():

            simulated = MoveValidator.simulate_move(
                board,
                move
            )

            expected = simulated.get_color_map()

            if expected == observation:
                candidates.append(move)

        return candidates

    def detect_move(
            self,
            board: BoardState,
            observation: dict[str, bool]
    ) -> str | None:

        candidates = self.detect_moves(
            board,
            observation
        )

        if len(candidates) == 1:
            return candidates[0]

        return None

    @staticmethod
    def changed_squares(
            previous: dict,
            current: dict
    ) -> list[str]:

        MoveDetector._validate_observation(previous)
        MoveDetector._validate_observation(current)

        return [
            square
            for square in previous
            if previous[square] != current[square]
        ]
