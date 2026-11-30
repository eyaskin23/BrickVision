
import chess
import pytest

from brickvision.model.board_state import BoardState


def test_initial_position():

    board = BoardState()

    assert sum(board.get_occupancy().values()) == 32
    assert board.turn == chess.WHITE


def test_apply_move():

    board = BoardState()
    board.apply_move("e2e4")

    assert not board.is_occupied("e2")
    assert board.is_occupied("e4")
    assert board.turn == chess.BLACK


def test_illegal_move():

    board = BoardState()

    with pytest.raises(ValueError):
        board.apply_move("e2e5")


def test_undo_move():

    board = BoardState()
    board.apply_move("e2e4")
    board.undo_move()

    assert board.get_fen() == chess.STARTING_FEN


def test_copy_is_independent():

    board = BoardState()
    copied = board.copy()

    copied.apply_move("e2e4")

    assert board.is_occupied("e2")
    assert not copied.is_occupied("e2")
