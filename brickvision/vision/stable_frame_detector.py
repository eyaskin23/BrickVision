
import time


class StableFrameDetector:
    """Confirms that a recognized board position remains stable."""

    def __init__(
            self,
            required_frames: int = 5,
            minimum_seconds: float = 0.7
    ):
        self.required_frames = required_frames
        self.minimum_seconds = minimum_seconds

        self._previous_observation = None
        self._first_seen = None

        self.stable_frames = 0

    def update(
            self,
            observation: dict[str, str]
    ) -> bool:

        now = time.monotonic()

        if observation == self._previous_observation:

            self.stable_frames += 1

        else:

            self._previous_observation = observation.copy()

            self.stable_frames = 1
            self._first_seen = now

        elapsed = now - self._first_seen

        return (
                self.stable_frames >= self.required_frames
                and elapsed >= self.minimum_seconds
        )

    def reset(self) -> None:

        self._previous_observation = None
        self._first_seen = None
        self.stable_frames = 0
