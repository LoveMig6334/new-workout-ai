"""Pairing helpers: which address the phone should dial, the per-run token, and
the QR code the dashboard shows.

The pair URL is `ws://<host>:<port>/v1/stream?token=<hex32>`. Over USB the
phone dials `127.0.0.1` after `adb reverse tcp:<port> tcp:<port>`; over Wi-Fi
it dials the Mac's LAN address (`lan_ip()`).
"""

from __future__ import annotations

import hmac
import io
import secrets
import socket
from urllib.parse import parse_qs, urlsplit

import segno

STREAM_PATH = "/v1/stream"
DEFAULT_PORT = 8765


def lan_ip() -> str:
    """Best guess at this machine's LAN address. Connecting a UDP socket sends no
    packets; it only asks the OS which interface would route to a public
    address. Falls back to loopback when offline."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))  # TEST-NET-1: never routed, nothing sent
        ip = sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()
    return ip if ip and not ip.startswith("0.") else "127.0.0.1"


def new_token() -> str:
    """128-bit random pairing token (32 hex chars)."""
    return secrets.token_hex(16)


def pair_url(host: str, port: int, token: str) -> str:
    return f"ws://{host}:{port}{STREAM_PATH}?token={token}"


def usb_pair_url(port: int, token: str) -> str:
    """URL for the USB path (`adb reverse tcp:<port> tcp:<port>`)."""
    return pair_url("127.0.0.1", port, token)


def adb_reverse_command(port: int) -> str:
    return f"adb reverse tcp:{port} tcp:{port}"


def check_request(path: str, token: str) -> int:
    """Validate the WebSocket upgrade request target. Returns an HTTP status:
    200 accept, 404 wrong path, 401 missing/wrong token (constant-time compare)."""
    parts = urlsplit(path)
    if parts.path.rstrip("/") != STREAM_PATH:
        return 404
    got = parse_qs(parts.query).get("token", [""])[0]
    if not got or not hmac.compare_digest(got.encode(), token.encode()):
        return 401
    return 200


def qr_png(url: str, *, scale: int = 6, border: int = 2) -> bytes:
    """PNG bytes of a QR code for `url` (pure Python; the dashboard shows it with
    `st.image`, so the UI never needs OpenCV)."""
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="png", scale=scale, border=border)
    return buf.getvalue()


def qr_terminal(url: str) -> str:
    """The QR code as text for a terminal (used by `python -m mobile`)."""
    buf = io.StringIO()
    segno.make(url, error="m").terminal(out=buf, compact=True, border=2)
    return buf.getvalue()
