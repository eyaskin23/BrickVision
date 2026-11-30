
from brickvision.model.game_state import GameState


class SynchronizationManager:
    """Coordinates physical and online chess positions."""

    def __init__(self, game: GameState):
        self.game = game

    def receive_online_move(self, move: str) -> None:
        """Register a move confirmed by Lichess."""

        self.game.online_board.apply_move(move)

    def confirm_physical_move(self, move: str) -> None:
        """Confirm that an online move exists physically."""

        pending = self.game.get_pending_moves()

        if not pending:
            raise ValueError("No pending online moves")

        if move != pending[0]:
            raise ValueError(
                f"Expected {pending[0]}, received {move}"
            )

        self.game.physical_board.apply_move(move)

    def next_required_move(self) -> str | None:
        """Return the next move required on the LEGO board."""

        pending = self.game.get_pending_moves()

        if pending:
            return pending[0]

        return None

    def is_synchronized(self) -> bool:
        return self.game.is_synchronized()

    def get_status(self) -> str:

        if self.is_synchronized():
            return "Boards synchronized"

        pending = self.next_required_move()

        if pending:
            return f"Move required: {pending}"

        return "Boards out of sync"
