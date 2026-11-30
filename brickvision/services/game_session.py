
from threading import Thread, Event

import chess

from brickvision.model.game_state import GameState
from brickvision.model.game_event import EventType

from brickvision.controller.game_controller import (
    GameController
)
from brickvision.services.lichess_client import LichessClient
from brickvision.services.game_stream import GameStream


class GameSession:
    """Manages a connected Lichess game."""

    def __init__(self, client: LichessClient):

        self.client = client

        self.game = None
        self.controller = None
        self.stream = None

        self._thread = None
        self._stop_event = Event()

    def connect(self) -> GameController:
        """Discover and initialize an active game."""

        if self._thread and self._thread.is_alive():
            raise RuntimeError("Session already running")

        active = self.client.get_single_game()

        game_id = active["gameId"]
        color = active["color"]

        if color not in ("white", "black"):
            raise ValueError("Invalid player color")

        self.stream = GameStream(
            self.client,
            game_id
        )

        self._updates = self.stream.updates()

        first = next(self._updates)

        if first.initial_fen is None:
            raise RuntimeError(
                "Missing initial game position"
            )

        self.game = GameState(
            game_id=game_id,
            player_color=(color == "white"),
            initial_fen=first.initial_fen
        )

        self.controller = GameController(
            self.game,
            self.client
        )

        self.controller.process_online_update(first)

        return self.controller

    def start(self) -> None:
        """Start listening for live game updates."""

        if self.controller is None:
            raise RuntimeError(
                "Connect to a game first"
            )

        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()

        self._thread = Thread(
            target=self._listen,
            name="BrickVision-GameStream",
            daemon=True
        )

        self._thread.start()

    def _listen(self) -> None:

        try:

            for update in self._updates:

                if self._stop_event.is_set():
                    break

                self.controller.process_online_update(
                    update
                )

                if not self.game.is_active():
                    break

        except Exception as error:

            self.controller._emit(
                EventType.ERROR,
                str(error)
            )

        finally:

            if self.game.is_active():

                self.game.disconnect()

                self.controller._emit(
                    EventType.DISCONNECTED,
                    "Game stream disconnected"
                )

    def stop(self) -> None:
        """Request that the stream listener stop."""

        self._stop_event.set()

        if self._thread:

            self._thread.join(timeout=2)

    def is_running(self) -> bool:

        return (
                self._thread is not None
                and self._thread.is_alive()
        )
