
import chess
import pytest

from brickvision.model.game_state import GameState
from brickvision.model.synchronization import (
    SynchronizationManager
)


def test_initial_synchronization():

    game = GameState("test-game", chess.WHITE)

    manager = SynchronizationManager(game)

    assert manager.is_synchronized()


def test_pending_online_move():

    game = GameState("test-game", chess.WHITE)
    manager = SynchronizationManager(game)

    manager.receive_online_move("e2e4")

    assert not manager.is_synchronized()
    assert manager.next_required_move() == "e2e4"


def test_confirm_physical_move():

    game = GameState("test-game", chess.WHITE)
    manager = SynchronizationManager(game)

    manager.receive_online_move("e2e4")
    manager.confirm_physical_move("e2e4")

    assert manager.is_synchronized()


def test_reject_incorrect_physical_move():

    game = GameState("test-game", chess.WHITE)
    manager = SynchronizationManager(game)

    manager.receive_online_move("e2e4")

    with pytest.raises(ValueError):
        manager.confirm_physical_move("d2d4")


def test_turn_management():

    game = GameState("test-game", chess.WHITE)
    manager = SynchronizationManager(game)

    game.start()

    assert game.is_our_turn()

    manager.receive_online_move("e2e4")
    manager.confirm_physical_move("e2e4")

    assert not game.is_our_turn()

    manager.receive_online_move("e7e5")

    assert not game.is_our_turn()

    manager.confirm_physical_move("e7e5")

    assert game.is_our_turn()
