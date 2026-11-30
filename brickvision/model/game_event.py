
from dataclasses import dataclass
from enum import Enum
from typing import Any


class EventType(Enum):

    GAME_STARTED = "game_started"
    GAME_FINISHED = "game_finished"

    ONLINE_MOVE = "online_move"
    PHYSICAL_MOVE = "physical_move"

    MOVE_SUBMITTED = "move_submitted"
    MOVE_CONFIRMED = "move_confirmed"
    MOVE_REJECTED = "move_rejected"

    SYNCHRONIZED = "synchronized"
    OUT_OF_SYNC = "out_of_sync"

    CONNECTED = "connected"
    DISCONNECTED = "disconnected"

    PROMOTION_REQUIRED = "promotion_required"
    AMBIGUOUS_MOVE = "ambiguous_move"

    ERROR = "error"


@dataclass(frozen=True)
class GameEvent:
    """Represents an event occurring during gameplay."""

    event_type: EventType
    message: str = ""
    data: Any = None
