
from dataclasses import dataclass
from collections.abc import Iterator

import chess

from brickvision.services.lichess_client import LichessClient


@dataclass(frozen=True)
class StreamUpdate:
    """Normalized information received from Lichess."""

    moves: tuple[str, ...]
    status: str
    initial_fen: str | None = None
    winner: str | None = None


class GameStream:
    """Reads and normalizes incoming Lichess events."""

    def __init__(
            self,
            client: LichessClient,
            game_id: str
    ):
        self.client = client
        self.game_id = game_id

    @staticmethod
    def parse_event(
            event: dict
    ) -> StreamUpdate | None:

        event_type = event.get("type")
        initial_fen = None

        if event_type == "gameFull":

            variant = event.get(
                "variant", {}
            ).get("key", "standard")

            if variant not in (
                    "standard",
                    "fromPosition"
            ):
                raise ValueError(
                    f"Unsupported variant: {variant}"
                )

            state = event["state"]

            initial_fen = event.get(
                "initialFen",
                "startpos"
            )

            if initial_fen == "startpos":
                initial_fen = chess.STARTING_FEN

        elif event_type == "gameState":

            state = event

        else:
            return None

        raw_moves = state.get("moves", "")

        if isinstance(raw_moves, str):
            moves = tuple(raw_moves.split())
        else:
            moves = tuple(raw_moves)

        return StreamUpdate(
            moves=moves,
            status=state["status"],
            initial_fen=initial_fen,
            winner=state.get("winner")
        )

    def updates(self) -> Iterator[StreamUpdate]:
        """Yield normalized updates from the server."""

        for event in self.client.stream_game(
                self.game_id
        ):

            update = self.parse_event(event)

            if update is not None:
                yield update
