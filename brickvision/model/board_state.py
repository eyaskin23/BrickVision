
import chess


class BoardState:
    """Represents a chess position and its move history."""

    def __init__(self, fen: str = chess.STARTING_FEN):
        self._board = chess.Board(fen)

    @property
    def turn(self) -> bool:
        return self._board.turn

    def get_fen(self) -> str:
        """Return the current position in FEN notation."""
        return self._board.fen()

    def get_piece(self, square: str):
        """Return the piece located at a square."""
        index = chess.parse_square(square)
        return self._board.piece_at(index)

    def is_occupied(self, square: str) -> bool:
        return self.get_piece(square) is not None

    def get_occupancy(self) -> dict[str, bool]:
        """Return the occupancy of all 64 squares."""

        return {
            chess.square_name(square):
                self._board.piece_at(square) is not None
            for square in chess.SQUARES
        }

    def get_color_map(self) -> dict[str, str]:
        """Return white, black or empty for each square."""

        result = {}

        for square in chess.SQUARES:
            name = chess.square_name(square)
            piece = self._board.piece_at(square)

            if piece is None:
                result[name] = "."

            elif piece.color == chess.WHITE:
                result[name] = "w"

            else:
                result[name] = "b"

        return result

    def get_legal_moves(self) -> list[str]:
        return [
            move.uci()
            for move in self._board.legal_moves
        ]

    def apply_move(self, move: str) -> None:
        """Apply a legal move to the board."""

        parsed_move = chess.Move.from_uci(move)

        if parsed_move not in self._board.legal_moves:
            raise ValueError(f"Illegal move: {move}")

        self._board.push(parsed_move)

    def undo_move(self) -> str:
        """Undo the most recently applied move."""

        if not self._board.move_stack:
            raise ValueError("No moves to undo")

        return self._board.pop().uci()

    def get_move_history(self) -> list[str]:
        return [
            move.uci()
            for move in self._board.move_stack
        ]

    def is_game_over(self) -> bool:
        return self._board.is_game_over()

    def reset(self) -> None:
        self._board.reset()

    def copy(self):
        copied = BoardState()
        copied._board = self._board.copy()
        return copied
