# BrickVision

**Turn your LEGO chessboard into a smart chessboard.**

BrickVision is an open-source, camera-powered chess application that connects a physical LEGO chessboard to Lichess. Using computer vision and adaptive machine learning, it recognizes physical chess moves and synchronizes them with an online game in real time.

Unlike electronic chessboards, BrickVision requires no sensors, wiring, microcontrollers, or modifications to the chess pieces. All you need is a physical board, a camera, and a computer.

Originally developed for the LEGO Traditional Chess Set (40719).

## Features

- Automatic camera discovery and selection by device name
- Support for built-in webcams, external cameras, and compatible iPhone Continuity Camera setups
- Automatic chessboard calibration, perspective correction, and orientation
- Adaptive recognition of white pieces, black pieces, and empty squares
- Motion detection and stable-position verification
- Legal move detection with limited tolerance for recognition errors
- Real-time Lichess integration through the Board API
- Visual instructions for replicating opponent moves
- Native PySide6 desktop interface with live camera and digital board previews
- Lichess account sign-in, username display, and customizable local avatar
- Create and accept chess challenges
- Captured-piece tracking from confirmed online move history
- Timestamped, human-readable game activity and turn announcements

## Requirements

### Hardware

- LEGO Traditional Chess Set (40719)
- Computer with a compatible camera
- Stable camera mount or positioning that keeps the entire board visible
- Internet connection for online gameplay

Other chessboards may work with the adaptive classifier, but have not been validated.

### Software

- Python 3.13 (development environment)
- OpenCV
- NumPy
- python-chess
- Berserk
- PySide6
- Requests
- pytest (development and testing)
- Lichess account and personal API token

BrickVision is being developed on macOS. Other operating systems and camera configurations have not been fully tested.

## Getting Started

### 1. Clone the Repository

Copy the repository URL from GitHub and run:

```bash
git clone YOUR_REPOSITORY_URL
cd BrickVision
```

Replace `YOUR_REPOSITORY_URL` with the actual clone URL.

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, use:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install opencv-python==4.12.0.88 numpy python-chess berserk PySide6 requests pytest
```

If the repository's `requirements.txt` is populated and current, you can instead run:

```bash
python -m pip install -r requirements.txt
```

### 4. Create a Lichess API Token

Visit [Lichess API token settings](https://lichess.org/account/oauth/token/create) and create a personal access token with the following permissions:

| Scope | Purpose |
| --- | --- |
| `board:play` | Play games through the Board API |
| `challenge:read` | Read incoming challenges |
| `challenge:write` | Create and accept challenges |

Challenge permissions are only needed for challenge management. BrickVision is a human-operated board interface, not a chess bot.

Keep your token private. Do not include it in source code, screenshots, or Git commits. The desktop application accepts it through a masked input field and retains it in memory during the session.

### 5. Launch BrickVision

```bash
python -m brickvision.ui.app
```

## How to Play

1. Set up all 32 pieces in their standard starting positions.
2. Position the camera above the board, with all 64 squares visible and consistent lighting.
3. Select your camera from the dropdown and click **Start camera**.
4. Wait for automatic calibration. Verify that the cream pieces are at the bottom, the brown pieces are at the top, and the white king is on e1. Use **Rotate board** if necessary.
5. Click **Train** and keep the board still while BrickVision learns its appearance.
6. Enter your Lichess API token and click **Sign in**.
7. Create or accept a challenge, or start a compatible game on Lichess. For initial testing, use a fresh casual Standard game with a slow time control, such as 15+10.
8. Click **Connect to Lichess** before any moves have been played. The current implementation expects exactly one active game.
9. When it is your turn, move your piece physically and remove your hand from the board.
10. When your opponent moves, follow the highlighted instructions and replicate their move on your physical board.

BrickVision submits uniquely identified legal moves automatically and waits for server confirmation before updating its confirmed game history. Always check the online position if the physical and digital boards disagree.

## How It Works

```mermaid
flowchart TD
    A[Camera frame] --> B[Automatic calibration and perspective correction]
    B --> C[Extract 64 square images]
    C --> D[Adaptive color and occupancy recognition]
    D --> E[Motion and stability checks]
    E --> F[Legal move inference]
    F --> G[Game controller]
    G <-->|Board API| H[Lichess]
    G --> I[Desktop UI and opponent move instructions]
```

### Computer Vision

OpenCV detects the chessboard intersections and estimates a perspective transformation to produce a normalized, top-down board image.

The board is divided into 64 square images, and orientation is determined using the appearance of the pieces in the starting position.

### Adaptive Recognition

Rather than relying on a large pretrained image model, BrickVision collects labeled examples directly from the user's starting position.

It extracts color, intensity, texture, and edge features and trains k-nearest-neighbor classifiers separately for light and dark squares.

Each square is classified as one of three categories:

- White piece
- Black piece
- Empty square

The displayed neighbor agreement is a measure of classifier consensus, not a validated accuracy percentage.

Piece identities are maintained by the chess model rather than independently recognized by the camera.

### Move Detection and Synchronization

BrickVision waits for a stable observation, simulates legal moves using python-chess, and compares the resulting positions with the camera observation.

Its tolerant matching implementation can allow one unrelated square error while requiring the affected squares to match. Ambiguous moves are not automatically submitted.

The game controller maintains separate physical and online board states.

The Lichess event stream confirms submitted moves and provides opponent moves.

Captured pieces are reconstructed from confirmed move history, rather than from camera counts.

## Project Structure

```text
BrickVision/
├── brickvision/
│   ├── __main__.py
│   ├── diagnostic.py
│   ├── recognition_demo.py
│   ├── play.py
│   ├── live_game.py
│   │
│   ├── vision/
│   │   ├── camera.py
│   │   ├── calibration.py
│   │   ├── automatic_calibration.py
│   │   ├── board_orientation.py
│   │   ├── board_image.py
│   │   ├── lego_detector.py
│   │   ├── detection_view.py
│   │   ├── square_features.py
│   │   ├── training_dataset.py
│   │   ├── adaptive_classifier.py
│   │   ├── board_recognition.py
│   │   ├── recognition_result.py
│   │   ├── move_detector.py
│   │   ├── motion_detector.py
│   │   └── stable_frame_detector.py
│   │
│   ├── model/
│   │   ├── board_state.py
│   │   ├── game_state.py
│   │   ├── game_event.py
│   │   ├── move_validator.py
│   │   └── synchronization.py
│   │
│   ├── services/
│   │   ├── lichess_client.py
│   │   ├── game_stream.py
│   │   └── game_session.py
│   │
│   ├── controller/
│   │   ├── game_controller.py
│   │   └── vision_controller.py
│   │
│   └── ui/
│       └── app.py
│
├── data/
│   ├── calibration/
│   └── samples/
│
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies

| Technology | Purpose |
| --- | --- |
| Python | Core application development |
| OpenCV | Image processing and computer vision |
| NumPy | Numerical operations and image manipulation |
| K-Nearest Neighbors | Adaptive piece classification |
| python-chess | Chess rules and legal move validation |
| Berserk | Lichess API communication |
| Requests | Account and challenge management |
| PySide6 | Desktop graphical user interface |
| Qt Multimedia | Camera discovery and video capture |
| pytest | Unit and integration testing |

## Development and Testing

Run the test suite:

```bash
python -m pytest -v
```

Additional development entry points:

| Command | Purpose |
| --- | --- |
| `python -m brickvision --camera 1` | Automatic calibration |
| `python -m brickvision.diagnostic --camera 1` | Basic piece detection |
| `python -m brickvision.recognition_demo --camera 1` | Adaptive recognition testing |
| `python -m brickvision.play` | Camera-independent Lichess testing |
| `python -m brickvision.live_game --camera 1` | Live camera gameplay |
| `python -m brickvision.ui.app` | Desktop application |

The numerical camera index is specific to the machine and is only used by the command-line tools. The desktop application lists camera names directly.

## Troubleshooting

| Problem | Suggested Solution |
| --- | --- |
| Camera not listed | Check operating-system camera permissions, connect the camera, and refresh the device list. |
| iPhone camera unavailable | Enable Continuity Camera, ensure the devices meet Apple's requirements, and check whether macOS exposes the iPhone to Qt. |
| Calibration fails | Keep the entire board visible, steady, and evenly illuminated. |
| Incorrect board orientation | Rotate the board preview before training. |
| Move not detected | Remove your hand, center the piece, check unrelated misclassifications, and wait for a stable frame. |
| Lichess authentication fails | Verify the token and its permissions. |
| Cannot connect to a game | Ensure exactly one fresh active Standard game exists. |
| Submission uncertain | Check the actual Lichess game before continuing; do not assume the move failed or resubmit blindly. |

## Development Status and Roadmap

BrickVision is an early-stage project. Physical move recognition and live Lichess gameplay have been demonstrated during development.

The latest desktop camera backend, challenge workflows, and broader device compatibility still require end-to-end testing.

### Implemented Features

- [x] Automatic chessboard calibration
- [x] Perspective correction
- [x] Automatic board orientation
- [x] Adaptive machine learning
- [x] White and black piece recognition
- [x] Motion detection
- [x] Stable-position detection
- [x] Legal move inference
- [x] Tolerant move detection
- [x] Lichess Board API integration
- [x] Real-time opponent move synchronization
- [x] Desktop graphical user interface
- [x] Lichess account authentication
- [x] Custom local profile picture
- [x] Challenge creation and acceptance
- [x] Captured-piece tracking
- [x] Automatic camera discovery
- [x] Named camera selection
- [x] Human-readable activity logs

### Planned Improvements

- [ ] Live chess clocks
- [ ] Algebraic move history
- [ ] Automatic incoming challenge notifications
- [ ] Resign and draw controls
- [ ] Reliable reconnection and interrupted-game recovery
- [ ] Improved recognition under changing lighting and occlusion
- [ ] More robust promotion handling
- [ ] Saved camera and recognition preferences
- [ ] Support and testing for additional physical chessboards
- [ ] Standalone macOS application
- [ ] Windows and Linux compatibility testing
- [ ] Application installers

## Contributing

Contributions, bug reports, and suggestions are welcome.

When reporting a recognition issue, include:

- Camera setup
- Physical chessboard configuration
- Physical move performed
- Expected behavior
- Actual behavior
- Relevant diagnostic output

Remove API tokens and other private information before sharing logs.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Run the test suite.
5. Submit a pull request.

## Acknowledgments

- [lichess-with-a-real-board](https://github.com/karayaman/lichess-with-a-real-board) — inspiration for camera-based physical chess integration and an earlier prototype.
- [Lichess](https://lichess.org/) — online chess platform and Board API.
- [OpenCV](https://opencv.org/) — computer vision.
- [python-chess](https://python-chess.readthedocs.io/) — chess rules and move validation.
- [Berserk](https://github.com/lichess-org/berserk) — Python client for Lichess.
- [Qt for Python](https://doc.qt.io/qtforpython-6/) — desktop interface and multimedia capture.

## License

The intended distribution license is GNU GPL v3.

Before publishing, the appropriate LICENSE file must be added, and any retained upstream code, copyright notices, and dependency obligations must be properly handled.

## Disclaimer

BrickVision is an independent community project and is not affiliated with or endorsed by LEGO or Lichess.

LEGO is a trademark of the LEGO Group.

---

**BrickVision — Physical Chess. Online Play.**