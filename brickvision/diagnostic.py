
import argparse
from pathlib import Path

import cv2

from brickvision.vision.camera import Camera
from brickvision.vision.calibration import BoardCalibration
from brickvision.vision.board_image import BoardImage
from brickvision.vision.lego_detector import LegoPieceDetector
from brickvision.vision.detection_view import DetectionView


def main():

    parser = argparse.ArgumentParser(
        description="BrickVision diagnostic"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    args = parser.parse_args()

    calibration_path = Path(
        "data/calibration/board.json"
    )

    if not calibration_path.exists():
        print("Please calibrate the board first.")
        return

    calibration = BoardCalibration.load(
        calibration_path
    )

    detector = LegoPieceDetector()

    print("BrickVision Diagnostic")
    print("E - Capture empty board reference")
    print("P - Print detected pieces")
    print("Q - Quit")

    try:

        with Camera(index=args.camera) as camera:

            while True:

                frame = camera.read()

                corrected = calibration.transform(
                    frame
                )

                board = BoardImage(corrected)

                occupancy = detector.detect_board(
                    board
                )

                preview = DetectionView.render(
                    board,
                    occupancy
                )

                count = sum(occupancy.values())

                cv2.putText(
                    preview,
                    f"Pieces: {count}",
                    (10, preview.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "BrickVision - Diagnostic",
                    preview
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("e"):

                    detector.set_reference(board)

                    print(
                        "Empty board reference captured."
                    )

                elif key == ord("p"):

                    pieces = [
                        name
                        for name, occupied
                        in occupancy.items()
                        if occupied
                    ]

                    print("Occupied squares:", pieces)
                    print("Total pieces:", len(pieces))

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
