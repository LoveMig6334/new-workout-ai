import ipaddress

import cv2
import numpy as np
import pytest

from mobile.pairing import (
    adb_reverse_command,
    check_request,
    lan_ip,
    new_token,
    pair_url,
    qr_png,
    qr_terminal,
    usb_pair_url,
)


def test_token_is_128_bit_hex_and_unique():
    a, b = new_token(), new_token()
    assert len(a) == 32 and int(a, 16) >= 0
    assert a != b


def test_pair_urls():
    assert (
        pair_url("192.168.0.106", 8765, "ab" * 16)
        == "ws://192.168.0.106:8765/v1/stream?token=" + "ab" * 16
    )
    assert usb_pair_url(8765, "t").startswith("ws://127.0.0.1:8765/v1/stream?token=t")
    assert adb_reverse_command(8765) == "adb reverse tcp:8765 tcp:8765"


def test_lan_ip_is_an_ipv4_address():
    ipaddress.IPv4Address(lan_ip())  # raises if not


@pytest.mark.parametrize(
    "path,status",
    [
        ("/v1/stream?token=secret", 200),
        ("/v1/stream/?token=secret", 200),
        ("/v1/stream?token=wrong", 401),
        ("/v1/stream?token=", 401),
        ("/v1/stream", 401),
        ("/v2/stream?token=secret", 404),
        ("/?token=secret", 404),
    ],
)
def test_check_request(path, status):
    assert check_request(path, "secret") == status


def test_qr_png_round_trips_through_a_decoder():
    url = pair_url("192.168.0.106", 8765, new_token())
    png = qr_png(url)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    decoded, _points, _ = cv2.QRCodeDetector().detectAndDecode(img)
    assert decoded == url


def test_qr_terminal_renders_text():
    text = qr_terminal("ws://127.0.0.1:8765/v1/stream?token=x")
    assert len(text.splitlines()) > 10
