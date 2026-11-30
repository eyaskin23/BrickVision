
import argparse
import os
from getpass import getpass
from pathlib import Path

import chess
import cv2

from brickvision.vision.camera import Camera
from brickvision.vision.automatic_calibration import (
    AutomaticCalibration
)
from brickvision.vision.board_orientation import BoardOrientation
from brickvision.vision.board_image import BoardImage
from brickvision.vision.board_recognition import BoardRecognition

from brickvision.controller.vision_controller import (
    VisionController
)

from brickvision.services.lichess_client import LichessClient
from brickvision.services.game_session import GameSession

from brickvision.recognition_demo import draw_predictions


CALIBRATION_PATH = Path(
    "data/calibration/board.json"
)

WINDOW = "BrickVision - Live Game"


def print_event(event):

    print(
        f"\n[{event.event_type.value.upper()}] "
        f"{event.message}",
        flush=True
    )


def draw_status(image, lines):

    preview = image.copy()

    height = 35 * len(lines) + 10

    preview = cv2.copyMakeBorder(
        preview,
        0,
        height,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    start = image.shape[0] + 30

    for index, line in enumerate(lines):

        cv2.putText(
            preview,
            line,
            (12, start + index * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

    return preview


def draw_required_move(image, move):

    if not move:
        return image

    preview = image.copy()

    size = image.shape[0] // 8

    def center(square):

        column = "abcdefgh".index(square[0])

        row = 8 - int(square[1])

        return (
            column * size + size // 2,
            row * size + size // 2
        )

    source = center(move[:2])
    destination = center(move[2:4])

    cv2.circle(
        preview,
        source,
        size // 3,
        (0, 165, 255),
        3
    )

    cv2.arrowedLine(
        preview,
        source,
        destination,
        (0, 165, 255),
        4,
        tipLength=0.25
    )

    cv2.circle(
        preview,
        destination,
        size // 3,
        (0, 255, 255),
        3
    )

    return preview


def main():

    parser = argparse.ArgumentParser(
        description="BrickVision live Lichess gameplay"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    args = parser.parse_args()

    token = os.environ.get("LICHESS_TOKEN")

    if not token:

        token = getpass(
            "Enter Lichess API token: "
        )

    client = LichessClient(token)

    print("Connected as:", client.get_username())

    session = GameSession(client)

    automatic = AutomaticCalibration()
    orientation = BoardOrientation()
    recognition = BoardRecognition()

    calibration = None
    controller = None
    vision = None

    training_frames = 0
    frame_number = 0

    required_training_frames = 5

    print("\nKeep all pieces in starting positions.")
    print("Automatic calibration will begin.")
    print("C - Connect to active Lichess game")
    print("M - Manually confirm pending physical move")
    print("Q - Quit")

    try:

        with Camera(index=args.camera) as camera:

            while True:

                frame = camera.read()

                frame_number += 1

                if calibration is None:

                    calibration = automatic.update(
                        frame
                    )

                    preview = draw_status(
                        frame,
                        ["Searching for chessboard..."]
                    )

                    if calibration is not None:

                        calibration = orientation.orient(
                            frame,
                            calibration
                        )

                        calibration.save(
                            CALIBRATION_PATH
                        )

                        print("Board calibrated.")

                else:

                    corrected = calibration.transform(
                        frame
                    )

                    board = BoardImage(corrected)

                    if not recognition.is_trained():

                        if frame_number % 10 == 0:

                            recognition.add_training_frame(
                                board
                            )

                            training_frames += 1

                            print(
                                f"Training: "
                                f"{training_frames}/"
                                f"{required_training_frames}"
                            )

                            if (
                                    training_frames
                                    >= required_training_frames
                            ):

                                recognition.train()

                                print("Recognition trained.")
                                print(
                                    "Start a fresh Lichess game "
                                    "and press C."
                                )

                        preview = draw_status(
                            corrected,
                            [
                                f"Training: {training_frames}/5"
                            ]
                        )

                    elif controller is None:

                        result = recognition.recognize(
                            board
                        )

                        preview = draw_predictions(
                            board,
                            result
                        )

                        preview = draw_status(
                            preview,
                            [
                                "Ready for Lichess",
                                "Press C to connect"
                            ]
                        )

                    else:

                        if controller.game.is_active():

                            vision.process_frame(
                                corrected
                            )

                        if vision.latest_result:

                            preview = draw_predictions(
                                board,
                                vision.latest_result
                            )

                        else:

                            preview = corrected.copy()

                        with controller._lock:

                            required = (
                                controller.next_required_move()
                            )

                            active = controller.game.is_active()

                            our_turn = controller.game.is_our_turn()

                            submitting = (
                                    controller._pending_submission
                                    is not None
                            )

                            uncertain = (
                                controller._submission_uncertain
                            )

                            status = (
                                controller.synchronization
                                .get_status()
                            )

                        if required:

                            preview = draw_required_move(
                                preview,
                                required
                            )

                        if not active:

                            message = "Game inactive"

                        elif submitting and uncertain:

                            message = "Submission uncertain"

                        elif submitting:

                            message = "Waiting for server confirmation"

                        elif required:

                            message = (
                                f"Move opponent: "
                                f"{required[:2]} -> "
                                f"{required[2:4]}"
                            )

                        elif our_turn:

                            message = "Your turn"

                        else:

                            message = "Waiting for opponent"

                        preview = draw_status(
                            preview,
                            [
                                message,
                                status,
                                vision.status
                            ]
                        )

                cv2.imshow(WINDOW, preview)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

                elif key == ord("c"):

                    if not recognition.is_trained():

                        print("Wait for training to finish.")

                        continue

                    if controller is not None:

                        print("Already connected.")

                        continue

                    result = recognition.recognize(board)

                    expected = {
                        chess.square_name(square):
                            (
                                "."
                                if piece is None
                                else "w"
                                if piece.color == chess.WHITE
                                else "b"
                            )
                        for square in chess.SQUARES
                        for piece in [
                            chess.Board().piece_at(square)
                        ]
                    }

                    if result.get_color_map() != expected:

                        print(
                            "Restore the starting position "
                            "before connecting."
                        )

                        continue

                    try:

                        candidate = session.connect()

                        if (
                                candidate.game.initial_fen
                                != chess.Board().fen()
                                or candidate.game.online_board
                                .get_move_history()
                                or not candidate.game.is_active()
                        ):

                            print(
                                "Use a fresh, active "
                                "Standard chess game."
                            )

                            break

                        controller = candidate

                        controller.add_listener(
                            print_event
                        )

                        vision = VisionController(
                            controller,
                            recognition
                        )

                        session.start()

                        print("Connected to game.")

                        print(
                            "Game ID:",
                            controller.game.game_id
                        )

                        print(
                            "Playing as:",
                            "White"
                            if controller.game.player_color
                            else "Black"
                        )

                    except Exception as error:

                        print("Connection failed:", error)

                elif key == ord("m"):

                    if (
                            controller is not None
                            and controller.game.is_active()
                    ):

                        required = (
                            controller.next_required_move()
                        )

                        if required:

                            print(
                                "Manually confirming:",
                                required
                            )

                            controller.confirm_pending_move(
                                required
                            )

                            vision.reset()

    finally:

        session.stop()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
