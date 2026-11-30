
from threading import RLock

from brickvision.model.board_state import BoardState
from brickvision.model.game_state import GameState
from brickvision.model.game_event import (
    GameEvent,
    EventType
)
from brickvision.model.move_validator import MoveValidator
from brickvision.model.synchronization import (
    SynchronizationManager
)

from brickvision.services.lichess_client import LichessClient
from brickvision.services.game_stream import StreamUpdate
from brickvision.vision.move_detector import MoveDetector


class GameController:
    """Coordinates physical and online gameplay."""

    def __init__(
            self,
            game: GameState,
            client: LichessClient
    ):

        self.game = game
        self.client = client

        self.synchronization = SynchronizationManager(
            game
        )

        self.detector = MoveDetector()

        self._listeners = []
        self._pending_submission = None
        self._submission_uncertain = False
        self._lock = RLock()

    def add_listener(self, listener) -> None:
        """Register an event listener."""

        self._listeners.append(listener)


    def process_color_observation(
            self,
            observation: dict[str, str]
    ) -> bool:
        """Process a stable board observation using piece colors."""

        with self._lock:

            if not self.game.is_active():
                return False

            if self._pending_submission is not None:
                return False

            physical = self.game.physical_board

            required = (
                self.synchronization.next_required_move()
            )

            # Handle a move already received from Lichess.
            if required is not None:

                expected = MoveValidator.simulate_move(
                    physical,
                    required
                )

                if observation != expected.get_color_map():
                    return False

                if len(required) == 5:

                    self._emit(
                        EventType.PROMOTION_REQUIRED,
                        "Confirm opponent's promotion",
                        required
                    )

                    return False

                self.confirm_pending_move(required)

                return True

            # Ignore observations when waiting for the opponent.
            if not self.game.is_our_turn():
                return False

            candidates = self.detector.detect_color_moves(
                physical,
                observation
            )

            if not candidates:
                return False

            if len(candidates) > 1:

                promotions = all(
                    len(move) == 5
                    for move in candidates
                )

                self._emit(
                    EventType.PROMOTION_REQUIRED
                    if promotions
                    else EventType.AMBIGUOUS_MOVE,
                    "Manual move selection required",
                    candidates
                )

                return False

            move = candidates[0]

        return self.submit_physical_move(move)

    def _emit(
            self,
            event_type: EventType,
            message: str = "",
            data=None
    ) -> None:

        event = GameEvent(
            event_type,
            message,
            data
        )

        for listener in self._listeners:
            listener(event)

    def start(self) -> None:

        with self._lock:

            self.game.start()

            self._emit(
                EventType.GAME_STARTED,
                "Game started"
            )

    def finish(self) -> None:

        with self._lock:

            self.game.finish()

            self._emit(
                EventType.GAME_FINISHED,
                "Game finished"
            )

    def submit_physical_move(
            self,
            move: str
    ) -> bool:
        """Submit a move played on the physical board."""

        with self._lock:

            if not self.game.is_our_turn():

                self._emit(
                    EventType.MOVE_REJECTED,
                    "It is not your turn"
                )

                return False

            if self._pending_submission is not None:
                return False

            if not MoveValidator.is_valid(
                    self.game.physical_board,
                    move
            ):

                self._emit(
                    EventType.MOVE_REJECTED,
                    f"Illegal move: {move}"
                )

                return False

            self._pending_submission = move

            self._submission_uncertain = False

        try:

            self.client.submit_move(
                self.game.game_id,
                move
            )

        except Exception as error:

            with self._lock:

                if self._pending_submission == move:
                    self._submission_uncertain = True

                self._emit(
                    EventType.ERROR,
                    f"Submission uncertain: {error}"
                )

            return False

        with self._lock:

            self._emit(
                EventType.MOVE_SUBMITTED,
                f"Sent move: {move}",
                move
            )

        return True

    def process_online_update(
            self,
            update: StreamUpdate
    ) -> None:
        """Apply all server-confirmed moves."""

        with self._lock:

            if update.initial_fen is not None:

                initial = BoardState(
                    update.initial_fen
                ).get_fen()

                if initial != self.game.initial_fen:
                    raise RuntimeError(
                        "Initial positions do not match"
                    )

            existing = (
                self.game.online_board
                .get_move_history()
            )

            incoming = list(update.moves)

            if incoming[:len(existing)] != existing:

                self.game.disconnect()

                self._emit(
                    EventType.OUT_OF_SYNC,
                    "Online move history changed"
                )

                return

            # Validate the complete update before
            # changing either of our actual boards.

            simulated = self.game.online_board.copy()

            new_moves = incoming[len(existing):]

            for move in new_moves:
                simulated.apply_move(move)

            for move in new_moves:

                self.synchronization.receive_online_move(
                    move
                )

                if move == self._pending_submission:

                    self.synchronization.confirm_physical_move(
                        move
                    )

                    self._pending_submission = None
                    self._submission_uncertain = False

                    self._emit(
                        EventType.MOVE_CONFIRMED,
                        f"Move confirmed: {move}",
                        move
                    )

                else:

                    self._emit(
                        EventType.ONLINE_MOVE,
                        f"Online move: {move}",
                        move
                    )

            if update.status == "started":
                self.game.start()

            elif update.status != "created":
                self.finish()

            self._report_synchronization()

    def process_observation(
            self,
            observation: dict[str, bool]
    ) -> bool:
        """Process a stable physical board observation."""

        with self._lock:

            if not self.game.is_active():
                return False

            physical = self.game.physical_board

            pending = (
                self.synchronization
                .next_required_move()
            )

            if pending is not None:

                expected = MoveValidator.simulate_move(
                    physical,
                    pending
                )

                if expected.get_occupancy() == observation:

                    # Occupancy cannot verify all captures
                    # or the selected promotion piece.

                    piece = physical.get_piece(
                        pending[2:4]
                    )

                    if piece is not None or len(pending) == 5:

                        self._emit(
                            EventType.AMBIGUOUS_MOVE,
                            "Manual confirmation required",
                            pending
                        )

                        return False

                    self.confirm_pending_move(pending)
                    return True

                return False

            if not self.game.is_our_turn():
                return False

            candidates = self.detector.detect_moves(
                physical,
                observation
            )

            if not candidates:
                return False

            if len(candidates) > 1:

                promotions = all(
                    len(move) == 5
                    for move in candidates
                )

                self._emit(
                    EventType.PROMOTION_REQUIRED
                    if promotions
                    else EventType.AMBIGUOUS_MOVE,
                    "Select the physical move",
                    candidates
                )

                return False

            move = candidates[0]

        return self.submit_physical_move(move)

    def confirm_pending_move(
            self,
            move: str
    ) -> None:
        """Manually confirm a move on the physical board."""

        with self._lock:

            self.synchronization.confirm_physical_move(
                move
            )

            self._emit(
                EventType.PHYSICAL_MOVE,
                f"Physical move confirmed: {move}",
                move
            )

            self._report_synchronization()

    def next_required_move(self) -> str | None:

        with self._lock:

            return (
                self.synchronization
                .next_required_move()
            )

    def _report_synchronization(self) -> None:

        if self.synchronization.is_synchronized():

            self._emit(
                EventType.SYNCHRONIZED,
                "Boards synchronized"
            )

        else:

            required = self.next_required_move()

            self._emit(
                EventType.OUT_OF_SYNC,
                f"Physical move required: {required}",
                required
            )
