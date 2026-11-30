
import os
from getpass import getpass

from brickvision.services.lichess_client import LichessClient
from brickvision.services.game_session import GameSession


def print_event(event):

    print(
        f"\n[{event.event_type.value.upper()}] "
        f"{event.message}",
        flush=True
    )


def main():

    token = os.environ.get("LICHESS_TOKEN")

    if not token:
        token = getpass("Enter Lichess API token: ")

    client = LichessClient(token)

    print(
        "Connected as:",
        client.get_username()
    )

    session = GameSession(client)

    controller = session.connect()

    controller.add_listener(print_event)

    print("Game ID:", controller.game.game_id)

    print(
        "Playing as:",
        "White"
        if controller.game.player_color
        else "Black"
    )

    session.start()

    print("\nAvailable commands:")
    print("move e2e4")
    print("confirm")
    print("board")
    print("status")
    print("quit")

    try:

        while True:

            command = input("\nBrickVision > ").strip()

            if command == "quit":
                break

            elif command.startswith("move "):

                move = command.split()[1]

                controller.submit_physical_move(
                    move
                )

            elif command == "confirm":

                required = (
                    controller.next_required_move()
                )

                if required:

                    controller.confirm_pending_move(
                        required
                    )

                else:
                    print("No pending move")

            elif command == "board":

                print(
                    "Online:",
                    controller.game.online_board.get_fen()
                )

                print(
                    "Physical:",
                    controller.game.physical_board.get_fen()
                )

            elif command == "status":

                print(
                    controller.synchronization.get_status()
                )

            else:
                print("Unknown command")

    finally:

        session.stop()


if __name__ == "__main__":
    main()
