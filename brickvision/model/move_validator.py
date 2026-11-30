
import chess

from brickvision.model.board_state import BoardState


class MoveValidator:
    """Validates chess moves without modifying the board."""

    @staticmethod
    def is_valid(
            board: BoardState,
            move: str
    ) -> bool:

        try:
            parsed = chess.Move.from_uci(move)
        except ValueError:
            return False

        return parsed.uci() in board.get_legal_moves()

    @staticmethod
    def get_moves_from(
            board: BoardState,
            square: str
    ) -> list[str]:

        chess.parse_square(square)

        return [
            move
            for move in board.get_legal_moves()
            if move[:2] == square
        ]

    @staticmethod
    def is_promotion(
            board: BoardState,
            move: str
    ) -> bool:

        if not MoveValidator.is_valid(board, move):
            return False

        parsed = chess.Move.from_uci(move)

        return parsed.promotion is not None

    @staticmethod
    def simulate_move(
            board: BoardState,
            move: str
    ) -> BoardState:

        simulated = board.copy()
        simulated.apply_move(move)

        return simulated
