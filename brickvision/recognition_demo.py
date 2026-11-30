
import argparse
from pathlib import Path

import cv2

from brickvision.vision.camera import Camera
from brickvision.vision.calibration import BoardCalibration
from brickvision.vision.board_image import BoardImage
from brickvision.vision.board_recognition import BoardRecognition
from brickvision.vision.board_orientation import BoardOrientation


CALIBRATION_PATH = Path(
    "data/calibration/board.json"
)


def draw_predictions(board, result):

    preview = board.image.copy()
    size = board.square_size

    colors = {
        "w": (0, 255, 0),
        "b": (255, 120, 0),
        ".": (160, 160, 160)
    }

    for name, prediction in result.predictions.items():

        column = "abcdefgh".index(name[0])
        row = 8 - int(name[1])

        x = column * size
        y = row * size

        color = colors[prediction.label]

        if prediction.confidence < 0.8:
            color = (0, 165, 255)

        cv2.rectangle(
            preview,
            (x + 1, y + 1),
            (x + size - 1, y + size - 1),
            color,
            2
        )

        if prediction.occupied:

            cv2.circle(
                preview,
                (
                    x + size // 2,
                    y + size // 2
                ),
                12,
                color,
                2
            )

        cv2.putText(
            preview,
            name,
            (x + 4, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

        label = (
            f"{prediction.label.upper()} "
            f"{prediction.confidence:.0%}"
        )

        cv2.putText(
            preview,
            label,
            (x + 4, y + size - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1
        )

    return preview


def print_results(result):

    print("\nRecognition results:")

    print("White:", result.count_white())
    print("Black:", result.count_black())
    print("Empty:", result.count_empty())

    print(
        "Neighbor agreement:",
        f"{result.average_confidence():.1%}"
    )

    print(
        "Uncertain squares:",
        result.uncertain_squares()
    )

    print("\nColor map:")

    colors = result.get_color_map()

    for rank in range(8, 0, -1):

        print(
            rank,
            " ".join(
                colors[file + str(rank)]
                for file in "abcdefgh"
            )
        )

    print("  a b c d e f g h")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if not CALIBRATION_PATH.exists():

        print("Calibrate your chessboard first.")
        return

    calibration = BoardCalibration.load(
        CALIBRATION_PATH
    )

    recognition = BoardRecognition()

    orientation = BoardOrientation()
    orientation_checked = False

    training_frames = 5
    collected = 0
    frame_number = 0

    result = None

    print("BrickVision Adaptive Recognition")
    print("Keep all pieces in starting positions.")
    print("Training will begin automatically.")
    print("T - Retrain from starting position")
    print("P - Print recognition results")
    print("Q - Quit")

    try:

        with Camera(index=args.camera) as camera:

            while True:

                frame = camera.read()
                frame_number += 1

                # Allow the camera exposure to stabilize.
                if frame_number < 30:
                    cv2.imshow(
                        "BrickVision - Adaptive Recognition",
                        frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                    continue

                # Verify orientation before collecting training data.
                if not orientation_checked:

                    calibration = orientation.orient(
                        frame,
                        calibration
                    )

                    calibration.save(CALIBRATION_PATH)

                    orientation_checked = True

                    print("Board orientation verified.")

                corrected = calibration.transform(frame)

                board = BoardImage(corrected)

                if not recognition.is_trained():

                    # Allow the camera to settle and
                    # space out training captures.
                    if (
                            frame_number > 30
                            and frame_number % 10 == 0
                    ):

                        recognition.add_training_frame(
                            board
                        )

                        collected += 1

                        print(
                            f"Training frame "
                            f"{collected}/{training_frames}"
                        )

                        if collected >= training_frames:

                            recognition.train()

                            print("Training complete.")

                            print(
                                recognition.dataset
                                .class_counts()
                            )

                    preview = corrected.copy()

                    cv2.putText(
                        preview,
                        f"Training: {collected}/5",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                else:

                    result = recognition.recognize(
                        board
                    )

                    preview = draw_predictions(
                        board,
                        result
                    )

                cv2.imshow(
                    "BrickVision - Adaptive Recognition",
                    preview
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("p"):

                    if result is not None:
                        print_results(result)

                elif key == ord("t"):
                    orientation_checked = False

                    recognition.reset()

                    collected = 0
                    frame_number = 0
                    result = None

                    print(
                        "Retraining. Keep pieces "
                        "in starting positions."
                    )

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
