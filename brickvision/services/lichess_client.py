
import berserk


class LichessClient:
    """Provides access to the official Lichess API."""

    def __init__(self, token: str):

        if not token or not token.strip():
            raise ValueError("API token is required")

        self._session = berserk.TokenSession(
            token.strip()
        )

        self._client = berserk.Client(
            session=self._session
        )

    def get_account(self) -> dict:
        return self._client.account.get()

    def get_username(self) -> str:
        return self.get_account()["username"]

    def get_active_games(self) -> list:
        return list(
            self._client.games.get_ongoing()
        )

    def get_single_game(self) -> dict:

        games = self.get_active_games()

        if not games:
            raise RuntimeError(
                "No active Lichess games found"
            )

        if len(games) > 1:
            raise RuntimeError(
                "Multiple active games found"
            )

        return games[0]

    def submit_move(
            self,
            game_id: str,
            move: str
    ) -> None:

        self._client.board.make_move(
            game_id,
            move
        )

    def stream_game(self, game_id: str):

        return self._client.board.stream_game_state(
            game_id
        )
