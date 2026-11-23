"""Relay one stdio stream to the WSL workbench through its loopback interface."""

import os
import socket
import sys
import threading


def main():
    with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=8) as connection:
        connection.settimeout(None)

        def forward_input():
            try:
                while data := os.read(sys.stdin.fileno(), 65536):
                    connection.sendall(data)
                connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        threading.Thread(target=forward_input, daemon=True).start()
        while data := connection.recv(65536):
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
