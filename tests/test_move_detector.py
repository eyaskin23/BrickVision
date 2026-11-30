
from brickvision.model.board_state import BoardState
from brickvision.vision.move_detector import MoveDetector


def test_detect_pawn_move():

    board = BoardState()
    detector = MoveDetector()

    observation = board.get_occupancy()

    observation["e2"] = False
    observation["e4"] = True

    assert detector.detect_move(
        board,
        observation
    ) == "e2e4"


def test_detect_knight_move():

    board = BoardState()
    detector = MoveDetector()

    observation = board.get_occupancy()

    observation["g1"] = False
    observation["f3"] = True

    assert detector.detect_move(
        board,
        observation
    ) == "g1f3"


def test_no_move():

    board = BoardState()
    detector = MoveDetector()

    assert detector.detect_move(
        board,
        board.get_occupancy()
    ) is None


def test_illegal_observation():

    board = BoardState()
    detector = MoveDetector()

    observation = board.get_occupancy()

    observation["e2"] = False
    observation["e5"] = True

    assert detector.detect_move(
        board,
        observation
    ) is None
