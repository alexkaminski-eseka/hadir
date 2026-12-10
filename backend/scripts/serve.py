"""Start the app so that other devices on the same network can open it.

Run from the backend folder:

    uv run --env-file ../.env python scripts/serve.py
    uv run --env-file ../.env python scripts/serve.py --port 8001

`make api` listens on this computer only, so a phone cannot open the join link. This
listens on every network interface and prints the address a phone can use.

If this computer has one address on its networks, the join link and its QR code carry
that address for this run, unless APP_BASE_URL already names an address a phone can
open. With several addresses, set APP_BASE_URL to the one on the phone's network.

Know this before using it:

- Everything is sent over plain http. Anyone on that network can read the chats and the
  coordinator's key as they pass. Use it with the demo's synthetic data, on a network
  you trust, and log in to the console on this computer at http://localhost.
- A firewall on this computer may block the phone. On Windows, allow inbound TCP on the
  port for private networks.
- Many guest networks stop one device from reaching another. A phone's own hotspot
  usually does not.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Listening beyond this computer is what this script is for.
EVERY_INTERFACE = "0.0.0.0"  # noqa: S104
ONLY_HERE = ("localhost", "127.0.0.1", "::1")


def only_here(configured: str) -> bool:
    """Whether the configured address is one that no other device can open."""
    configured = configured.strip()
    return not configured or urlsplit(configured).hostname in ONLY_HERE


def found_here() -> list[str]:
    """This computer's IPv4 addresses, as its own name resolves. Nothing is sent."""
    try:
        return socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        return []


def usable(found: list[str]) -> list[str]:
    """The addresses another device could reach: not loopback, not self-assigned."""
    return [address for address in found if not address.startswith(("127.", "169.254."))]


def join_address(found: list[str], port: int, *, configured: str) -> str | None:
    """The address to put into the join link for this run, or None to leave it as it is.

    A configured address is kept, unless it is a localhost address: no phone can open
    that. With no address or several, nothing is chosen, because a wrong guess gives a QR
    code that leads nowhere.
    """
    if not only_here(configured) or len(found) != 1:
        return None
    return f"http://{found[0]}:{port}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the app for devices on this network.")
    parser.add_argument("--port", type=int, default=8000, help="the port to listen on")
    args = parser.parse_args()

    found = usable(found_here())
    configured = os.environ.get("APP_BASE_URL", "")
    chosen = join_address(found, args.port, configured=configured)
    if chosen:
        os.environ["APP_BASE_URL"] = chosen

    print(f"The console, on this computer:  http://localhost:{args.port}")
    for address in found:
        print(f"Other devices on this network:  http://{address}:{args.port}")
    if chosen:
        print(f"The join link and its QR code carry {chosen} for this run.")
    elif not only_here(configured):
        print(f"The join link carries APP_BASE_URL as set: {configured.strip()}.")
    elif found:
        print("Several addresses: set APP_BASE_URL to the one on the phone's network.")
    else:
        print("No network address was found, so a phone cannot reach this computer.")
    print("Plain http: anyone on this network can read what is sent. Synthetic data only.")
    print("If a phone cannot connect, check this computer's firewall.", flush=True)

    uvicorn.run("hadir.api.main:create", factory=True, host=EVERY_INTERFACE, port=args.port)


if __name__ == "__main__":
    main()
