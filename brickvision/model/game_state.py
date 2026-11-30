
from enum import Enum

import chess

from brickvision.model.board_state import BoardState


class GameStatus(Enum):
    WAITING = "waiting"
    ACTIVE = "active"
    FINISHED = "finished"
    DISCONNECTED = "disconnected"


class GameState:
    """Stores the state of a BrickVision game."""

    def __init__(
            self,
            game_id: str,
            player_color: bool,
            initial_fen: str = chess.STARTING_FEN
    ):

        self.game_id = game_id
        self.player_color = player_color

        self.initial_fen = BoardState(initial_fen).get_fen()

        self.physical_board = BoardState(initial_fen)
        self.online_board = BoardState(initial_fen)

        self.status = GameStatus.WAITING

    def start(self) -> None:
        self.status = GameStatus.ACTIVE

    def finish(self) -> None:
        self.status = GameStatus.FINISHED

    def disconnect(self) -> None:
        self.status = GameStatus.DISCONNECTED

    def is_active(self) -> bool:
        return self.status == GameStatus.ACTIVE

    def is_our_turn(self) -> bool:
        return (
                self.is_active()
                and self.online_board.turn == self.player_color
                and self.is_synchronized()
        )

    def is_synchronized(self) -> bool:

        return (
                self.physical_board.get_fen()
                == self.online_board.get_fen()

                and self.physical_board.get_move_history()
                == self.online_board.get_move_history()
        )

    def get_pending_moves(self) -> list[str]:

        physical = self.physical_board.get_move_history()
        online = self.online_board.get_move_history()

        if online[:len(physical)] != physical:
            raise RuntimeError(
                "Physical and online move histories diverged"
            )

        return online[len(physical):]
