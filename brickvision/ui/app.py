"""BrickVision desktop interface. Run with python -m brickvision.ui.app."""
import os
import queue
import threading
import time
from datetime import datetime
from urllib.parse import quote
import requests

import chess
import cv2
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtMultimedia import QCamera, QMediaDevices, QMediaCaptureSession, QVideoSink
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QLineEdit,
    QSpinBox, QVBoxLayout, QHBoxLayout, QGridLayout, QPlainTextEdit,
    QGroupBox, QMessageBox, QSizePolicy, QInputDialog, QFileDialog, QComboBox,
)

from brickvision.vision.automatic_calibration import AutomaticCalibration
from brickvision.vision.board_orientation import BoardOrientation
from brickvision.vision.board_image import BoardImage
from brickvision.vision.board_recognition import BoardRecognition
from brickvision.controller.vision_controller import VisionController
from brickvision.services.lichess_client import LichessClient
from brickvision.services.game_session import GameSession
from brickvision.recognition_demo import draw_predictions
from brickvision.live_game import draw_required_move


def captured_pieces(initial_fen, moves):
    """Replay confirmed history; include en passant and promoted pieces."""
    board = chess.Board(initial_fen)
    captured = {"White": [], "Black": []}
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError("Invalid confirmed move history")
        victim = board.piece_at(move.to_square)
        if board.is_en_passant(move):
            victim = chess.Piece(chess.PAWN, not board.turn)
        if victim:
            captured["White" if board.turn else "Black"].append(victim.symbol())
        board.push(move)
    return captured


class AccountWorker(QThread):
    """One explicit account operation per worker; never logs credentials."""
    result = Signal(str, object)
    failed = Signal(str)

    def __init__(self, token, action, value=None):
        super().__init__()
        self.token, self.action, self.value = token, action, value

    def run(self):
        try:
            headers = {"Authorization": "Bearer " + self.token, "Accept": "application/json"}
            path, method, data = "/api/account", "GET", None
            if self.action == "list":
                path = "/api/challenge"
            elif self.action == "create":
                username, minutes, increment, color = self.value
                path = "/api/challenge/" + quote(username, safe="")
                method = "POST"
                data = {"rated": "false", "variant": "standard", "clock.limit": minutes * 60,
                        "clock.increment": increment, "color": color}
            elif self.action in ("accept", "decline"):
                path = "/api/challenge/" + quote(self.value, safe="") + "/" + self.action
                method = "POST"
            response = requests.request(method, "https://lichess.org" + path,
                                        headers=headers, data=data, timeout=12, allow_redirects=False)
            if not 200 <= response.status_code < 300:
                self.failed.emit(f"Lichess request failed (HTTP {response.status_code}). Check token permissions or challenge status.")
                return
            self.result.emit(self.action, response.json())
        except Exception as exc:
            self.failed.emit(f"Account request failed ({type(exc).__name__}). Check connection.")
        finally:
            self.token = None


class CameraFrames:
    """Thread-safe latest-frame mailbox; Qt owns the actual camera."""
    def __init__(self, stop_event):
        self.stop_event = stop_event
        self.frames = queue.Queue(maxsize=1)

    def publish(self, frame):
        try:
            self.frames.put_nowait(frame)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(frame)
            except queue.Full:
                pass

    def read(self):
        deadline = time.monotonic() + 15
        while not self.stop_event.is_set():
            try:
                return self.frames.get(timeout=0.2)
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise RuntimeError("No camera frames received")
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class GameWorker(QThread):
    frame_ready = Signal(QImage)
    snapshot_ready = Signal(object)
    message = Signal(str)
    promotion = Signal(object)

    def __init__(self):
        super().__init__()
        self.commands = queue.Queue()
        self.stop_requested = threading.Event()
        self.camera_frames = CameraFrames(self.stop_requested)
        self._last_promotion = None

    def request(self, action, value=None):
        self.commands.put((action, value))

    def stop(self):
        self.stop_requested.set()

    def on_game_event(self, event):
        kind = event.event_type.value
        labels = {"move_submitted": "MOVE SENT", "move_confirmed": "YOUR MOVE CONFIRMED",
                  "online_move": "ONLINE MOVE RECEIVED", "physical_move": "PHYSICAL MOVE CONFIRMED",
                  "out_of_sync": "ACTION REQUIRED", "synchronized": "HISTORY SYNCHRONIZED",
                  "game_finished": "GAME OVER", "error": "ERROR"}
        self.message.emit(f"{labels.get(kind, kind.replace('_', ' ').upper())} | {event.message}")
        if event.event_type.value == "promotion_required" and isinstance(event.data, list):
            options = tuple(event.data)
            if options != self._last_promotion:
                self._last_promotion = options
                self.promotion.emit(options)

    def send_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.frame_ready.emit(image)

    def run(self):
        session = controller = vision = calibration = None
        recognition = BoardRecognition()
        automatic = AutomaticCalibration()
        orientation = BoardOrientation()
        training = 0
        frames = 0
        result = None
        ready = False
        initial = chess.Board()
        expected = {chess.square_name(s): ('.' if initial.piece_at(s) is None else 'w' if initial.piece_at(s).color else 'b') for s in chess.SQUARES}
        last_ui = 0.0
        try:
            with self.camera_frames as camera:
                while not self.stop_requested.is_set():
                    frame = camera.read()
                    if frame is None:
                        break
                    frames += 1
                    preview = frame
                    status = 'Searching for chessboard…'
                    required = None
                    submitting = False
                    active = False
                    online_fen = physical_fen = chess.STARTING_FEN
                    game_id = ''
                    player = ''
                    sync = 'Not connected'
                    history = []
                    captured = {'White': [], 'Black': []}
                    turn = ''
                    if calibration is None:
                        calibration = automatic.update(frame)
                        if calibration is not None:
                            calibration = orientation.orient(frame, calibration)
                            calibration.save('data/calibration/board.json')
                            self.message.emit('Board calibrated. Verify cream pieces are at the bottom, then click Train.')
                    else:
                        corrected = calibration.transform(frame)
                        board = BoardImage(corrected)
                        preview = corrected
                        status = 'Verify orientation, then click Train'
                        if 0 < training <= 5 and not recognition.is_trained():
                            if frames % 10 == 0:
                                recognition.add_training_frame(board)
                                training += 1
                                if training == 6:
                                    recognition.train()
                                    self.message.emit('Training complete. Start a fresh casual Standard game on Lichess.')
                            status = f'Training {min(training - 1, 5)}/5 — keep board still'
                        if recognition.is_trained():
                            if controller is None:
                                result = recognition.recognize(board)
                                ready = result.get_color_map() == expected
                                status = 'Ready to connect' if ready else 'Restore starting position'
                            else:
                                with controller._lock:
                                    active = controller.game.is_active()
                                if active:
                                    vision.process_frame(corrected)
                                result = vision.latest_result
                                with controller._lock:
                                    required = controller.next_required_move()
                                    submitting = controller._pending_submission is not None
                                    active = controller.game.is_active()
                                    game_id = controller.game.game_id
                                    player = 'White' if controller.game.player_color else 'Black'
                                    online_fen = controller.game.online_board.get_fen()
                                    physical_fen = controller.game.physical_board.get_fen()
                                    sync = controller.synchronization.get_status()
                                    history = controller.game.online_board.get_move_history()
                                    captured = captured_pieces(controller.game.initial_fen, history)
                                    turn = 'White' if controller.game.online_board.turn else 'Black' 
                                    if not active:
                                        status = f'Game {controller.game.status.value}'
                                    elif controller._submission_uncertain:
                                        status = 'Submission uncertain — check Lichess'
                                    elif submitting:
                                        status = 'Waiting for server confirmation'
                                    elif required:
                                        status = f'Replicate online move: {required[:2]} → {required[2:4]}'
                                    elif controller.game.is_our_turn():
                                        status = 'Your turn'
                                    else:
                                        status = 'Waiting for opponent'
                                status += f' | {vision.status}'
                            if result is not None:
                                preview = draw_predictions(board, result)
                            if required:
                                preview = draw_required_move(preview, required)

                    # All user commands execute on this worker, not the GUI thread.
                    try:
                        action, value = self.commands.get_nowait()
                    except queue.Empty:
                        action = None
                    if action == 'rotate' and calibration is not None and controller is None:
                        import numpy as np
                        from brickvision.vision.calibration import BoardCalibration
                        calibration = BoardCalibration(np.roll(calibration.corners, -1, axis=0), calibration.board_size)
                        calibration.save('data/calibration/board.json')
                        recognition.reset()
                        training = 0
                        ready = False
                        result = None
                    elif action == 'train' and calibration is not None and controller is None:
                        recognition.reset()
                        training = 1
                        ready = False
                        result = None
                    elif action == 'connect' and controller is None:
                        if not ready:
                            self.message.emit('Train on the starting position before connecting.')
                        else:
                            self.message.emit('Connecting to Lichess…')
                            try:
                                client = LichessClient(value)
                                candidate_session = GameSession(client)
                                candidate = candidate_session.connect()
                                if (candidate.game.initial_fen != chess.STARTING_FEN or candidate.game.online_board.get_move_history() or not candidate.game.is_active()):
                                    candidate_session.stop()
                                    raise ValueError('Use a fresh active Standard game with no moves played.')
                                candidate.add_listener(self.on_game_event)
                                session = candidate_session
                                controller = candidate
                                vision = VisionController(controller, recognition)
                                session.start()
                                self.message.emit('Connected to game ' + controller.game.game_id)
                            except Exception as exc:
                                # Never print a token or a request containing it.
                                self.message.emit(f'Connection failed ({type(exc).__name__}). Check token, permissions and active game.')
                            finally:
                                value = None
                    elif action == 'confirm' and controller is not None:
                        try:
                            # Confirm only the specific move shown when clicked.
                            with controller._lock:
                                if controller.game.is_active() and controller.next_required_move() == value and value:
                                    controller.confirm_pending_move(value)
                                    vision.reset()
                        except (ValueError, RuntimeError) as exc:
                            self.message.emit(str(exc))
                    elif action == 'promotion' and controller is not None:
                        if value:
                            controller.submit_physical_move(value)
                        self._last_promotion = None

                    now = time.monotonic()
                    if now - last_ui >= 0.10:
                        self.send_frame(preview)
                        self.snapshot_ready.emit(dict(status=status, calibrated=calibration is not None,
                            ready=ready and controller is None, connected=controller is not None,
                            active=active, required=required, submitting=submitting, sync=sync,
                            online_fen=online_fen, physical_fen=physical_fen, game_id=game_id,
                            player=player, captured=captured, turn=turn, counts=None if result is None else (result.count_white(), result.count_black(), result.count_empty()),
                            agreement=None if result is None else result.average_confidence()))
                        last_ui = now
        except Exception as exc:
            self.message.emit(f'Camera/game stopped: {type(exc).__name__}. Check camera and game connection.')
        finally:
            if session is not None:
                session.stop()
            self.message.emit('Camera closed. Online game is not resigned automatically.')


class ChessBoardWidget(QWidget):
    GLYPHS = {'K':'♔','Q':'♕','R':'♖','B':'♗','N':'♘','P':'♙','k':'♚','q':'♛','r':'♜','b':'♝','n':'♞','p':'♟︎'}

    def __init__(self):
        super().__init__()
        grid = QGridLayout(self)
        grid.setSpacing(0)
        grid.setContentsMargins(0, 0, 0, 0)
        self.cells = {}
        for row in range(8):
            for col in range(8):
                square = chess.square(col, 7-row)
                label = QLabel()
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                label.setMinimumSize(36, 36)
                label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                label.setFont(QFont('Arial Unicode MS', 26))
                grid.addWidget(label, row, col+1)
                self.cells[square] = label
            rank = QLabel(str(8-row)); rank.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(rank, row, 0)
        for col, file in enumerate('abcdefgh'):
            label = QLabel(file); label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(label, 8, col+1)
        self.set_position(chess.STARTING_FEN)

    def set_position(self, fen, required=None):
        board = chess.Board(fen)
        highlights = {required[:2], required[2:4]} if required else set()
        for square, label in self.cells.items():
            piece = board.piece_at(square)
            label.setText(self.GLYPHS[piece.symbol()] if piece else '')
            light = (chess.square_file(square) + chess.square_rank(square)) % 2 == 1
            bg = '#e8dcc4' if light else '#916d52'
            border = '3px solid #e9a23b' if chess.square_name(square) in highlights else '0px'
            label.setStyleSheet(f'background:{bg}; color:#211c19; border:{border};')


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('BrickVision — Physical chess, online play')
        self.resize(1180, 820)
        self.worker = None
        self.latest_image = None
        self.snapshot = {}
        self.closing = False
        self.account_worker = None
        self.account_token = None
        self.username = ''
        self.last_state = None
        root = QWidget(); self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        heading = QLabel('BrickVision'); heading.setObjectName('heading')
        layout.addWidget(heading)
        layout.addWidget(QLabel('Camera-powered chessboard  /  Lichess'))
        controls = QHBoxLayout()
        self.camera = QComboBox()
        self.camera.setAccessibleName('Available cameras')
        self.media_devices = QMediaDevices(self)
        self.media_devices.videoInputsChanged.connect(self.refresh_cameras)
        self.qt_camera = None
        self.capture_session = None
        self.video_sink = None
        self.refresh_button = QPushButton('Refresh cameras')
        self.refresh_button.clicked.connect(self.refresh_cameras)
        self.start_button = QPushButton('Start camera'); self.start_button.clicked.connect(self.start_camera)
        self.rotate_button = QPushButton('Rotate board'); self.rotate_button.clicked.connect(lambda: self.send('rotate'))
        self.train_button = QPushButton('Train'); self.train_button.clicked.connect(self.train)
        self.stop_button = QPushButton('Stop'); self.stop_button.clicked.connect(self.stop_camera)
        for item in (QLabel('Camera'), self.camera, self.refresh_button, self.start_button, self.rotate_button, self.train_button, self.stop_button): controls.addWidget(item)
        controls.addStretch(); layout.addLayout(controls)
        connection = QHBoxLayout()
        self.token = QLineEdit(); self.token.setPlaceholderText('Lichess API token (board:play)'); self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setText(os.environ.get('LICHESS_TOKEN', ''))
        self.connect_button = QPushButton('Connect to Lichess'); self.connect_button.clicked.connect(self.connect_game)
        self.login_button = QPushButton('Sign in'); self.login_button.clicked.connect(self.login)
        connection.addWidget(self.token, 1); connection.addWidget(self.login_button); connection.addWidget(self.connect_button); layout.addLayout(connection)
        account = QHBoxLayout()
        self.avatar = QLabel('♞'); self.avatar.setAlignment(Qt.AlignmentFlag.AlignCenter); self.avatar.setFixedSize(44,44)
        self.avatar.setStyleSheet('background:#365b4a;border-radius:22px;font-size:23px;')
        self.account_name = QLabel('Not signed in')
        photo = QPushButton('Choose local avatar'); photo.clicked.connect(self.choose_avatar)
        self.challenge_button = QPushButton('New challenge'); self.challenge_button.clicked.connect(self.create_challenge)
        self.inbox_button = QPushButton('Incoming challenges'); self.inbox_button.clicked.connect(lambda: self.account_request('list'))
        for item in (self.avatar, self.account_name, photo, self.challenge_button, self.inbox_button): account.addWidget(item)
        account.addStretch(); layout.addLayout(account)
        panels = QHBoxLayout()
        left = QGroupBox('Live LEGO board'); ll = QVBoxLayout(left)
        self.preview = QLabel('Start camera with all pieces in starting positions'); self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(320, 320); self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        ll.addWidget(self.preview, 1); panels.addWidget(left, 3)
        right = QGroupBox('Online position'); rl = QVBoxLayout(right)
        self.digital = ChessBoardWidget(); rl.addWidget(self.digital, 1)
        self.game_info = QLabel('No active game'); rl.addWidget(self.game_info)
        self.captured_white = QLabel('Captured by White: —'); self.captured_white.setWordWrap(True); rl.addWidget(self.captured_white)
        self.captured_black = QLabel('Captured by Black: —'); self.captured_black.setWordWrap(True); rl.addWidget(self.captured_black)
        self.confirm_button = QPushButton('Confirm physical opponent move'); self.confirm_button.clicked.connect(self.confirm)
        rl.addWidget(self.confirm_button); panels.addWidget(right, 2); layout.addLayout(panels, 1)
        self.status = QLabel('Ready to start'); self.status.setObjectName('status'); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.details = QLabel(''); self.details.setWordWrap(True); layout.addWidget(self.details)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(250); self.log.setMaximumHeight(180); self.log.setAccessibleName('Game activity log'); layout.addWidget(QLabel('Game activity')); layout.addWidget(self.log)
        self.setStyleSheet('''QWidget {background:#171b23;color:#e8eaf0;font-size:13px;} QLabel#heading {font-size:29px;font-weight:700;} QLabel#status {font-size:17px;font-weight:600;color:#a9d7c1;} QGroupBox {border:1px solid #404a58;border-radius:8px;margin-top:12px;padding-top:12px;font-weight:600;} QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 4px;} QPushButton,QLineEdit,QSpinBox,QComboBox {background:#293341;border:1px solid #465364;border-radius:6px;padding:8px;} QPushButton:hover {background:#3a495a;} QPushButton:disabled {color:#78818b;background:#222730;} QPlainTextEdit {background:#10141b;border:1px solid #404a58;}''')
        self.refresh_cameras()
        self.update_controls()

    def log_message(self, message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        self.log.appendPlainText(line)
        print(line, flush=True)

    def choose_avatar(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose local avatar', '', 'Images (*.png *.jpg *.jpeg *.webp)')
        if path:
            pixmap = QPixmap(path)
            if not pixmap.isNull():
                self.avatar.setPixmap(pixmap.scaled(44, 44, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def login(self):
        token = self.token.text().strip()
        if not token:
            QMessageBox.warning(self, 'Token required', 'Enter your Lichess token.'); return
        self.account_request('login', token=token)

    def account_request(self, action, value=None, token=None):
        if self.account_worker is not None: return
        token = token or self.account_token
        if not token: return
        worker = AccountWorker(token, action, value)
        self.account_worker = worker
        if action == "login": self._login_token = token
        worker.result.connect(self.account_result)
        worker.failed.connect(self.log_message)
        worker.finished.connect(self.account_finished)
        worker.start(); self.update_controls()

    def account_finished(self):
        worker = self.account_worker
        self.account_worker = None
        self._login_token = None
        if worker: worker.deleteLater()
        self.update_controls()
        if self.closing: QTimer.singleShot(0, self.close)

    def account_result(self, action, data):
        if action == 'login':
            self.account_token = self._login_token
            self._login_token = None
            self.token.clear()
            self.username = data.get('username', 'Lichess player')
            self.account_name.setText('Signed in: ' + self.username)
            self.log_message('SIGNED IN | ' + self.username)
        elif action == 'list':
            incoming = data.get('in', [])
            if not incoming:
                QMessageBox.information(self, 'Challenges', 'No incoming challenges.'); return
            labels = []
            for c in incoming:
                who = (c.get('challenger') or {}).get('name', 'Unknown')
                clock = (c.get('timeControl') or {}).get('show', 'Unknown time control')
                variant = (c.get('variant') or {}).get('key', 'unknown')
                labels.append(f"{who} | {clock} | {variant} | {'rated' if c.get('rated') else 'casual'} | {c['id']}")
            chosen, ok = QInputDialog.getItem(self, 'Incoming challenges', 'Select a challenge:', labels, 0, False)
            if not ok: return
            challenge = incoming[labels.index(chosen)]
            if (challenge.get('variant') or {}).get('key') != 'standard':
                QMessageBox.warning(self, 'Unsupported variant', 'BrickVision currently supports Standard chess only.'); return
            if QMessageBox.question(self, 'Accept challenge', 'Accept ' + chosen + '?') == QMessageBox.StandardButton.Yes:
                QTimer.singleShot(0, lambda: self.after_account('accept', challenge['id']))
        elif action == 'create':
            self.log_message('CHALLENGE SENT | Waiting for opponent to accept. Connect to game once accepted.')
        elif action == 'accept':
            self.log_message('CHALLENGE ACCEPTED | Click Connect to Lichess with your board ready.')

    def after_account(self, action, value):
        if self.account_worker is not None:
            QTimer.singleShot(100, lambda: self.after_account(action, value)); return
        if not self.closing: self.account_request(action, value)

    def create_challenge(self):
        username, ok = QInputDialog.getText(self, 'New challenge', 'Opponent Lichess username:')
        if not ok or not username.strip(): return
        minutes, ok = QInputDialog.getInt(self, 'Time control', 'Minutes per player:', 15, 10, 180)
        if not ok: return
        increment, ok = QInputDialog.getInt(self, 'Time control', 'Increment in seconds:', 10, 0, 60)
        if not ok: return
        color, ok = QInputDialog.getItem(self, 'Your color', 'Play as:', ['random', 'white', 'black'], 0, False)
        if not ok: return
        if QMessageBox.question(self, 'Send challenge', f'Challenge {username.strip()} to casual Standard {minutes}+{increment}, color {color}?') == QMessageBox.StandardButton.Yes:
            self.account_request('create', (username.strip(), minutes, increment, color))

    def refresh_cameras(self):
        if self.worker is not None:
            return
        selected = self.camera.currentData()
        self.camera.clear()
        devices = QMediaDevices.videoInputs()
        for device in devices:
            self.camera.addItem(device.description(), bytes(device.id()))
        if selected is not None:
            index = self.camera.findData(selected)
            if index >= 0:
                self.camera.setCurrentIndex(index)
        if not devices:
            self.camera.addItem('No cameras available', None)
        self.update_controls()

    def receive_video_frame(self, frame):
        if self.worker is None or not frame.isValid():
            return
        image = frame.toImage().convertToFormat(QImage.Format.Format_RGB888)
        if image.isNull():
            return
        # Respect row padding and copy before handing data across threads.
        pixels = np.frombuffer(image.constBits(), dtype=np.uint8)
        rgb = pixels.reshape(image.height(), image.bytesPerLine())[:, :image.width()*3]
        rgb = rgb.reshape(image.height(), image.width(), 3)
        self.worker.camera_frames.publish(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def camera_error(self, error, message):
        if error != QCamera.Error.NoError:
            self.log_message('CAMERA ERROR | ' + message)
            self.stop_camera()

    def release_camera(self):
        if self.qt_camera is not None:
            self.qt_camera.stop()
        if self.capture_session is not None:
            self.capture_session.setCamera(None)
            self.capture_session.setVideoSink(None)
        for obj in (self.qt_camera, self.capture_session, self.video_sink):
            if obj is not None:
                obj.deleteLater()
        self.qt_camera = self.capture_session = self.video_sink = None

    def start_camera(self):
        if self.worker is not None: return
        self.snapshot = {}
        selected = self.camera.currentData()
        device = next((d for d in QMediaDevices.videoInputs() if bytes(d.id()) == selected), None)
        if device is None:
            self.refresh_cameras()
            QMessageBox.warning(self, 'Camera unavailable', 'Select an available camera and try again.')
            return
        self.worker = GameWorker()
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.snapshot_ready.connect(self.show_snapshot)
        self.worker.message.connect(self.log_message)
        self.worker.promotion.connect(self.choose_promotion)
        self.worker.finished.connect(self.worker_finished)
        self.qt_camera = QCamera(device, self)
        self.capture_session = QMediaCaptureSession(self)
        self.video_sink = QVideoSink(self)
        self.capture_session.setCamera(self.qt_camera)
        self.capture_session.setVideoSink(self.video_sink)
        self.video_sink.videoFrameChanged.connect(self.receive_video_frame)
        self.qt_camera.errorOccurred.connect(self.camera_error)
        self.worker.start()
        self.qt_camera.start()
        self.log_message('CAMERA | Opening ' + device.description())
        self.update_controls()

    def send(self, action, value=None):
        if self.worker: self.worker.request(action, value)

    def train(self):
        if QMessageBox.question(self, 'Train recognition', 'Are all 32 pieces in their correct starting positions, with cream pieces at the bottom?') == QMessageBox.StandardButton.Yes:
            self.send('train')

    def connect_game(self):
        token = self.account_token or self.token.text().strip()
        if not token:
            QMessageBox.warning(self, 'Token required', 'Enter a Lichess token with board:play permission.'); return
        self.connect_button.setEnabled(False)
        self.send('connect', token); self.token.clear()

    def confirm(self):
        move = self.snapshot.get('required')
        if move and QMessageBox.question(self, 'Confirm physical move', f'Have you physically completed {move}?') == QMessageBox.StandardButton.Yes:
            self.send('confirm', move)

    def choose_promotion(self, options):
        move, ok = QInputDialog.getItem(self, 'Promotion', 'Select the piece you actually placed:', list(options), 0, False)
        self.send('promotion', move if ok else None)

    def show_frame(self, image):
        self.latest_image = image
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def show_snapshot(self, snapshot):
        self.snapshot = snapshot
        self.status.setText(snapshot['status'])
        if snapshot['connected']:
            state = (snapshot['active'], snapshot['turn'], snapshot['required'], snapshot['submitting'])
            if state != self.last_state:
                if not snapshot['active']: message = 'GAME INACTIVE'
                elif snapshot['required']: message = 'ACTION REQUIRED | Replicate ' + snapshot['required'][:2] + ' to ' + snapshot['required'][2:4]
                elif snapshot['submitting']: message = 'WAIT | Server confirmation pending'
                elif snapshot['turn'] == snapshot['player']: message = 'YOUR TURN | ' + snapshot['player'] + ' to move'
                else: message = 'OPPONENT TURN | ' + snapshot['turn'] + ' to move'
                self.log_message(message)
                self.last_state = state
        for color, label in [('White', self.captured_white), ('Black', self.captured_black)]:
            pieces = snapshot.get('captured', {}).get(color, [])
            label.setText(f'Captured by {color} ({len(pieces)}): ' + (' '.join(ChessBoardWidget.GLYPHS[p] for p in pieces) or '—'))
        self.digital.set_position(snapshot['online_fen'], snapshot['required'])
        self.game_info.setText(f"Game: {snapshot['game_id']}  |  Playing: {snapshot['player']}" if snapshot['connected'] else 'No active game')
        counts = snapshot['counts']
        metrics = f'  |  White {counts[0]} · Black {counts[1]} · Empty {counts[2]}  |  Neighbor agreement {snapshot["agreement"]:.0%}' if counts else ''
        self.details.setText('Confirmed history: ' + snapshot['sync'] + metrics)
        self.update_controls()

    def update_controls(self):
        running = self.worker is not None
        s = self.snapshot
        self.login_button.setEnabled(self.account_worker is None and not s.get('connected', False))
        available = bool(self.account_token) and self.account_worker is None and not s.get('active', False)
        self.challenge_button.setEnabled(available)
        self.inbox_button.setEnabled(available)
        self.start_button.setEnabled(not running and self.camera.currentData() is not None)
        self.refresh_button.setEnabled(not running)
        self.camera.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.rotate_button.setEnabled(running and s.get('calibrated', False) and not s.get('connected', False))
        self.train_button.setEnabled(self.rotate_button.isEnabled())
        self.connect_button.setEnabled(running and s.get('ready', False) and not s.get('connected', False))
        self.confirm_button.setEnabled(running and s.get('active', False) and bool(s.get('required')) and not s.get('submitting', False))

    def stop_camera(self):
        if self.worker:
            self.worker.stop(); self.release_camera(); self.status.setText('Stopping…'); self.stop_button.setEnabled(False)

    def worker_finished(self):
        self.release_camera()
        worker = self.worker
        self.worker = None
        if worker: worker.deleteLater()
        self.snapshot = {}; self.last_state = None; self.update_controls()
        self.refresh_cameras()
        self.status.setText('Stopped')
        if self.closing: QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if self.account_worker is not None:
            self.closing = True; event.ignore(); return
        if self.worker is not None:
            self.closing = True; self.stop_camera(); event.ignore()
        else:
            event.accept()


def main():
    app = QApplication([])
    window = MainWindow(); window.show()
    app.exec()


if __name__ == '__main__':
    main()
