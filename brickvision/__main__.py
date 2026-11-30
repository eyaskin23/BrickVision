
import argparse

import cv2
import numpy as np

from brickvision.vision.camera import Camera
from brickvision.vision.calibration import BoardCalibration
from brickvision.vision.automatic_calibration import (
    AutomaticCalibration
)
from brickvision.vision.board_orientation import BoardOrientation


CALIBRATION_PATH = "data/calibration/board.json"


def draw_corners(
        frame: np.ndarray,
        corners: np.ndarray
) -> np.ndarray:
    """Draw the detected chessboard boundaries."""

    preview = frame.copy()

    points = corners.astype(np.int32)

    cv2.polylines(
        preview,
        [points],
        True,
        (0, 255, 0),
        3
    )

    labels = ["a8", "h8", "h1", "a1"]

    for index, point in enumerate(points):

        x, y = point

        cv2.circle(
            preview,
            (x, y),
            7,
            (0, 255, 0),
            -1
        )

        cv2.putText(
            preview,
            labels[index],
            (x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return preview


def draw_grid(board: np.ndarray) -> np.ndarray:
    """Draw the 64 chessboard squares."""

    preview = board.copy()

    size = board.shape[0] // 8

    for index in range(1, 8):

        position = index * size

        cv2.line(
            preview,
            (position, 0),
            (position, board.shape[0] - 1),
            (0, 255, 0),
            1
        )

        cv2.line(
            preview,
            (0, position),
            (board.shape[1] - 1, position),
            (0, 255, 0),
            1
        )

    for row in range(8):

        for column in range(8):

            square = (
                    "abcdefgh"[column]
                    + str(8 - row)
            )

            cv2.putText(
                preview,
                square,
                (
                    column * size + 5,
                    row * size + 18
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

    return preview


def main():

    parser = argparse.ArgumentParser(
        description="BrickVision automatic calibration"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    args = parser.parse_args()

    automatic = AutomaticCalibration(
        board_size=640,
        required_frames=5,
        tolerance=5.0
    )

    orientation = BoardOrientation()

    calibration = None

    print("BrickVision Automatic Calibration")
    print("Place the empty board in view.")
    print("R - Recalibrate")
    print("T - Rotate board orientation")
    print("S - Save calibration")
    print("Q - Quit")

    try:

        with Camera(index=args.camera) as camera:

            while True:

                frame = camera.read()
                preview = frame.copy()

                if calibration is None:

                    calibration = automatic.update(
                        frame
                    )

                    if calibration is not None:

                        calibration = orientation.orient(
                            frame,
                            calibration
                        )

                        calibration.save(
                            CALIBRATION_PATH
                        )

                        print("Chessboard detected successfully.")
                        print("Board automatically oriented.")
                        print("Calibration automatically saved.")

                if calibration is not None:

                    preview = draw_corners(
                        frame,
                        calibration.corners
                    )

                    corrected = calibration.transform(
                        frame
                    )

                    cv2.imshow(
                        "BrickVision - Corrected Board",
                        draw_grid(corrected)
                    )

                    status = "Board calibrated"

                    color = (0, 255, 0)

                else:

                    status = (
                        "Searching for board... "
                        f"{automatic.stable_frames}/"
                        f"{automatic.required_frames}"
                    )

                    color = (0, 255, 255)

                cv2.putText(
                    preview,
                    status,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                cv2.imshow(
                    "BrickVision - Calibration",
                    preview
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("r"):

                    calibration = None
                    automatic.reset()

                    print("Searching for board again.")

                elif key == ord("t"):

                    if calibration is not None:

                        rotated_corners = np.roll(
                            calibration.corners,
                            -1,
                            axis=0
                        )

                        calibration = BoardCalibration(
                            rotated_corners,
                            calibration.board_size
                        )

                        calibration.save(
                            CALIBRATION_PATH
                        )

                        print("Board orientation rotated.")

                elif key == ord("s"):

                    if calibration is not None:

                        calibration.save(
                            CALIBRATION_PATH
                        )

                        print("Calibration saved.")

    finally:

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
