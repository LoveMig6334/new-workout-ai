"""`MobileGateway` — the WebSocket server the Android thin client connects to.

Runs an asyncio `websockets` server on its own daemon thread ("mobile-gateway")
and bridges it to plain threads:

* **Uplink.** Each binary message (protocol v1 header + JPEG) lands in a
  one-slot latest-frame buffer — a newer frame overwrites an unread one
  (drop-stale, like `LLMWorker`/`TTSWorker`). JPEGs are *not* decoded here;
  `mobile.capture.StreamCapture` decodes only the frames the engine reads.
* **Downlink.** When an owner `attach()`es a snapshot source (the dashboard's
  engine today, a headless server later), a per-client pump sends a `state`
  message whenever `snapshot.seq` changes (polled at `downlink_hz`) and
  forwards cue events. Controls from the phone (`start`/`pause`/`resume`/
  `language`) call `begin_routine()`/`pause()`/`resume()`/`set_language()` on the attached controls object.

One active client: a newer authenticated connection replaces the current one
(close 4409). The gateway is a process-wide singleton (`get_gateway`) so it
outlives engine rebuilds — the phone stays connected across `release_engine()`.

No Streamlit, no OpenCV, no model imports (see CLAUDE.md module split).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, Callable, Optional

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from mobile.audio import phone_clip
from mobile.pairing import (
    DEFAULT_PORT,
    check_request,
    lan_ip,
    new_token,
    pair_url,
    usb_pair_url,
)
from mobile.rig import pose_message
from mobile.protocol import (
    GOODBYE,
    FORWARDED_EVENT_KINDS,
    Control,
    FrameHeader,
    Hello,
    Ping,
    ProtocolError,
    ack_message,
    decode_frame,
    dumps,
    error_message,
    event_message,
    parse_client_message,
    AUDIO_KIND_COACH,
    AUDIO_KIND_CUE,
    AudioHeader,
    encode_audio,
    pong_message,
    state_message,
    welcome_message,
)

log = logging.getLogger(__name__)

CLOSE_PROTOCOL_ERROR = 4400
CLOSE_REPLACED = 4409

_CONTROL_METHODS = {
    "start": "begin_routine",
    "pause": "pause",
    "resume": "resume",
    "language": "set_language",
}
# A consumer that read a frame within this window counts as "active": only then
# is an overwritten, never-read frame a real drop.
_CONSUMER_ACTIVE_S = 1.0


@dataclass(frozen=True)
class UplinkFrame:
    header: FrameHeader
    jpeg: bytes
    recv_ts: float  # time.monotonic() when the message arrived
    recv_seq: int  # gateway-wide, +1 per accepted frame (never resets)
    client_id: int


@dataclass(frozen=True)
class ClientInfo:
    id: int
    device: str
    app: str
    camera: dict
    remote: str
    connected_at: float
    audio: bool = False  # hello asked for the coach's voice on the phone


@dataclass(frozen=True)
class _Attachment:
    generation: int
    snapshot_fn: Callable[[], Any]
    events_fn: Optional[Callable[[int], list]] = None
    controls: Any = None


@dataclass
class _Rate:
    """Frames/s and kbit/s over a sliding window."""

    window_s: float = 1.0
    samples: deque = field(default_factory=deque)

    def add(self, ts: float, nbytes: int) -> None:
        self.samples.append((ts, nbytes))
        self._trim(ts)

    def _trim(self, now: float) -> None:
        while self.samples and now - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    def read(self, now: float) -> tuple[float, float]:
        self._trim(now)
        n = len(self.samples)
        kbps = sum(b for _, b in self.samples) * 8 / 1000.0 / self.window_s
        return n / self.window_s, kbps


class MobileGateway:
    def __init__(
        self,
        port: int = DEFAULT_PORT,
        *,
        host: str = "0.0.0.0",
        token: Optional[str] = None,
        advertise_host: Optional[str] = None,
        downlink_hz: float = 15.0,
        hello_timeout_s: float = 5.0,
        ping_interval_s: float = 2.0,
        ping_timeout_s: float = 10.0,
        max_frame_bytes: int = 8 * 1024 * 1024,
    ):
        self.host = host
        self.requested_port = port
        self.token = token or new_token()
        self.session = new_token()[:12]
        self._advertise_host = advertise_host
        self._downlink_period = 1.0 / downlink_hz
        self._hello_timeout_s = hello_timeout_s
        self._ping_interval_s = ping_interval_s
        self._ping_timeout_s = ping_timeout_s
        self._max_frame_bytes = max_frame_bytes

        self._lifecycle = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop: Optional[asyncio.Event] = None
        self._start_error: Optional[BaseException] = None
        self._port: Optional[int] = None

        # Everything below is shared with non-asyncio threads; guarded by _cond.
        self._cond = threading.Condition()
        self._ws: Optional[ServerConnection] = None
        self._client: Optional[ClientInfo] = None
        self._next_client_id = 0
        self._latest: Optional[UplinkFrame] = None
        self._recv_seq = 0
        self._departures = 0  # phones that said goodbye (see _said_goodbye)
        self._delivered_seq = 0
        self._delivered_capture_ts_us: Optional[int] = None
        self._delivered_header: Optional[FrameHeader] = None
        self._audio_seq = 0
        self._last_delivery_ts = float("-inf")
        self._frames_total = 0
        self._bytes_total = 0
        self._overwritten = 0
        self._rate = _Rate()
        self._attachment: Optional[_Attachment] = None
        self._attach_generation = 0

    # ── lifecycle ──────────────────────────────────────────────────────────

    def start(self) -> "MobileGateway":
        """Bind and serve on a daemon thread. Idempotent. Raises RuntimeError if
        the port cannot be bound (e.g. already in use)."""
        with self._lifecycle:
            if self._thread is not None:
                return self
            ready = threading.Event()
            self._start_error = None
            thread = threading.Thread(
                target=self._run, args=(ready,), name="mobile-gateway", daemon=True
            )
            thread.start()
            if not ready.wait(timeout=10.0):
                raise RuntimeError("mobile gateway did not start within 10 s")
            if self._start_error is not None:
                thread.join(timeout=1.0)
                raise RuntimeError(
                    f"mobile gateway could not listen on {self.host}:"
                    f"{self.requested_port}: {self._start_error}"
                ) from self._start_error
            self._thread = thread
            log.info("mobile gateway listening on %s:%s", self.host, self._port)
            return self

    def close(self) -> None:
        with self._lifecycle:
            thread, loop, stop = self._thread, self._loop, self._stop
            if thread is None:
                return
            if loop is not None and stop is not None:
                loop.call_soon_threadsafe(stop.set)
            thread.join(timeout=5.0)
            self._thread = None
        with self._cond:
            self._ws = None
            self._client = None
            self._latest = None
            self._cond.notify_all()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def port(self) -> int:
        """The bound port (differs from `requested_port` when that was 0)."""
        return self._port if self._port is not None else self.requested_port

    @property
    def pair_url(self) -> str:
        return pair_url(self._advertise_host or lan_ip(), self.port, self.token)

    @property
    def usb_pair_url(self) -> str:
        return usb_pair_url(self.port, self.token)

    def _run(self, ready: threading.Event) -> None:
        try:
            asyncio.run(self._main(ready))
        except Exception as exc:  # pragma: no cover - defensive
            self._start_error = self._start_error or exc
            ready.set()

    async def _main(self, ready: threading.Event) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        try:
            server = await serve(
                self._handler,
                self.host,
                self.requested_port,
                process_request=self._process_request,
                compression=None,  # JPEG is already compressed; deflate only burns CPU
                max_size=self._max_frame_bytes,
                ping_interval=self._ping_interval_s,
                ping_timeout=self._ping_timeout_s,
                server_header="klaisen-gateway",
            )
        except OSError as exc:
            self._start_error = exc
            ready.set()
            return
        self._port = server.sockets[0].getsockname()[1]
        ready.set()
        try:
            await self._stop.wait()
        finally:
            server.close()
            await server.wait_closed()

    # ── handshake + per-connection handler ─────────────────────────────────

    def _process_request(self, connection, request):
        status = check_request(request.path, self.token)
        if status == 200:
            return None
        reason = "bad pairing token" if status == 401 else "unknown path"
        return connection.respond(HTTPStatus(status), f"{reason}\n")

    async def _handler(self, ws: ServerConnection) -> None:
        hello = await self._await_hello(ws)
        if hello is None:
            return
        client_id, old_ws = self._register(ws, hello)
        if old_ws is not None:
            try:
                await old_ws.close(CLOSE_REPLACED, "replaced by a newer client")
            except Exception:  # pragma: no cover - old socket already gone
                pass
        log.info("phone connected: %s (%s)", hello.device, ws.remote_address)
        pump = asyncio.create_task(self._downlink(ws))
        try:
            await ws.send(dumps(welcome_message(self.session)))
            async for message in ws:
                if isinstance(message, (bytes, bytearray, memoryview)):
                    header, jpeg = decode_frame(bytes(message))
                    self._store_frame(header, jpeg, client_id)
                    await ws.send(dumps(ack_message(header.seq)))
                else:
                    await self._on_text(ws, message)
        except ProtocolError as exc:
            await ws.close(CLOSE_PROTOCOL_ERROR, _reason(str(exc)))
        except ConnectionClosed:
            pass
        finally:
            pump.cancel()
            self._unregister(client_id, left=_said_goodbye(ws))
            log.info("phone disconnected: %s", hello.device)

    async def _await_hello(self, ws: ServerConnection) -> Optional[Hello]:
        try:
            first = await asyncio.wait_for(ws.recv(), self._hello_timeout_s)
        except (TimeoutError, asyncio.TimeoutError):
            await ws.close(CLOSE_PROTOCOL_ERROR, "hello required")
            return None
        except ConnectionClosed:
            return None
        if not isinstance(first, str):
            await ws.close(CLOSE_PROTOCOL_ERROR, "hello required before frames")
            return None
        try:
            msg = parse_client_message(first)
        except ProtocolError as exc:
            await ws.close(CLOSE_PROTOCOL_ERROR, _reason(str(exc)))
            return None
        if not isinstance(msg, Hello):
            await ws.close(CLOSE_PROTOCOL_ERROR, "first message must be hello")
            return None
        return msg

    async def _on_text(self, ws: ServerConnection, text: str) -> None:
        msg = parse_client_message(text)  # ProtocolError -> close 4400
        if isinstance(msg, Ping):
            await ws.send(dumps(pong_message(msg.id, msg.ts_us)))
        elif isinstance(msg, Control):
            error = await self._dispatch_control(msg)
            if error:
                await ws.send(dumps(error_message(error)))
        elif isinstance(msg, Hello):
            await ws.send(dumps(error_message("duplicate hello ignored")))

    async def _dispatch_control(self, msg: Control) -> Optional[str]:
        action = msg.action
        args = () if msg.language is None else (msg.language,)
        with self._cond:
            att = self._attachment
        if att is None or att.controls is None:
            return f"'{action}' ignored: no engine attached"
        method = getattr(att.controls, _CONTROL_METHODS[action], None)
        if method is None:
            return f"'{action}' is not supported by the attached engine"
        try:
            await asyncio.to_thread(method, *args)
        except Exception as exc:
            log.exception("control %s failed", action)
            return f"'{action}' failed: {exc}"
        return None

    # ── shared state (called from the asyncio thread) ──────────────────────

    def _register(
        self, ws: ServerConnection, hello: Hello
    ) -> tuple[int, Optional[ServerConnection]]:
        with self._cond:
            self._next_client_id += 1
            old = self._ws
            self._ws = ws
            self._client = ClientInfo(
                id=self._next_client_id,
                device=hello.device,
                app=hello.app,
                camera=dict(hello.camera),
                remote=_fmt_addr(ws.remote_address),
                connected_at=time.monotonic(),
                audio=hello.audio,
            )
            self._latest = None  # never hand out the previous phone's frame
            self._delivered_header = None  # its geometry belongs to the old phone
            self._rate = _Rate()
            self._cond.notify_all()
            return self._next_client_id, old

    def _unregister(self, client_id: int, left: bool = False) -> None:
        with self._cond:
            # A replaced connection's cleanup must not clear its successor.
            if self._client is not None and self._client.id == client_id:
                self._ws = None
                self._client = None
                self._latest = None
                self._departures += left
                self._cond.notify_all()

    def _store_frame(self, header: FrameHeader, jpeg: bytes, client_id: int) -> None:
        now = time.monotonic()
        with self._cond:
            if self._client is None or self._client.id != client_id:
                return  # a replaced connection still draining
            if (
                self._latest is not None
                and self._latest.recv_seq > self._delivered_seq
                and now - self._last_delivery_ts < _CONSUMER_ACTIVE_S
            ):
                # A frame the (active) engine never got to read. Frames that
                # pile up while nothing reads — e.g. during the model load —
                # are not drops and are not counted.
                self._overwritten += 1
            self._recv_seq += 1
            self._latest = UplinkFrame(header, jpeg, now, self._recv_seq, client_id)
            self._frames_total += 1
            self._bytes_total += len(jpeg)
            self._rate.add(now, len(jpeg))
            self._cond.notify_all()

    # ── downlink pump ──────────────────────────────────────────────────────

    async def _downlink(self, ws: ServerConnection) -> None:
        generation = None
        last_state_seq = None
        last_event_seq = 0
        while True:
            await asyncio.sleep(self._downlink_period)
            with self._cond:
                att = self._attachment
                capture_ts = self._delivered_capture_ts_us
                header = self._delivered_header
            if att is None:
                generation = None
                continue
            try:
                snap = att.snapshot_fn()
                if att.generation != generation:
                    # New engine attached: start its event stream "now", no replay.
                    generation = att.generation
                    last_state_seq = None
                    last_event_seq = getattr(snap, "last_event_seq", 0)
                if snap.seq != last_state_seq:
                    last_state_seq = snap.seq
                    await ws.send(dumps(state_message(snap, capture_ts_us=capture_ts)))
                    pose = pose_message(snap, header)
                    if pose is not None:
                        await ws.send(dumps(pose))
                if att.events_fn is not None:
                    for ev in att.events_fn(last_event_seq):
                        last_event_seq = max(last_event_seq, ev.seq)
                        kind = str(getattr(ev.kind, "value", ev.kind))
                        if kind in FORWARDED_EVENT_KINDS:
                            await ws.send(dumps(event_message(ev)))
            except ConnectionClosed:
                return
            except Exception:
                log.exception("mobile downlink pump error (continuing)")

    # ── public, thread-safe API ────────────────────────────────────────────

    def attach(
        self,
        snapshot_fn: Callable[[], Any],
        events_fn: Optional[Callable[[int], list]] = None,
        controls: Any = None,
    ) -> None:
        """Start pushing `snapshot_fn()` (an `EngineSnapshot`) to the phone and
        route its controls to `controls`. Replaces any previous attachment."""
        with self._cond:
            self._attach_generation += 1
            self._attachment = _Attachment(
                self._attach_generation, snapshot_fn, events_fn, controls
            )

    def detach(self) -> None:
        with self._cond:
            self._attachment = None

    @property
    def attached(self) -> bool:
        with self._cond:
            return self._attachment is not None

    @property
    def connected(self) -> bool:
        with self._cond:
            return self._client is not None

    @property
    def client(self) -> Optional[ClientInfo]:
        with self._cond:
            return self._client

    def latest(self) -> Optional[UplinkFrame]:
        with self._cond:
            return self._latest

    @property
    def departures(self) -> int:
        """How many phones left on purpose (tapped Disconnect), as opposed to
        dropping off the network."""
        with self._cond:
            return self._departures

    def wait_frame(
        self, after_recv_seq: int, timeout: float, departures: Optional[int] = None
    ) -> Optional[UplinkFrame]:
        """Block until a frame newer than `after_recv_seq` exists (returns the
        newest one) or `timeout` elapses (returns None). With `departures` (the
        count the caller has seen), a phone leaving on purpose ends the wait."""
        with self._cond:
            self._cond.wait_for(
                lambda: (
                    (departures is not None and self._departures != departures)
                    or (
                        self._latest is not None
                        and self._latest.recv_seq > after_recv_seq
                    )
                ),
                timeout=max(0.0, timeout),
            )
            latest = self._latest
            if latest is not None and latest.recv_seq > after_recv_seq:
                return latest
            return None

    def note_delivered(self, frame: UplinkFrame) -> None:
        """Called by the capture when the engine reads `frame`: it no longer
        counts as overwritten, and its phone timestamp is echoed in `state`."""
        with self._cond:
            self._delivered_seq = max(self._delivered_seq, frame.recv_seq)
            self._delivered_capture_ts_us = frame.header.capture_ts_us
            self._delivered_header = frame.header
            self._last_delivery_ts = time.monotonic()

    def send_audio(
        self, audio: bytes, suffix: str, kind: str = "cue"
    ) -> Optional[float]:
        """Push one TTS clip to the phone (binary type 0x02). Returns the clip's
        duration in seconds if it was handed to a phone that asked for audio
        (hello `"audio": true`), else None — the caller then plays it locally.
        Thread-safe; never blocks on the network for more than a moment."""
        with self._cond:
            ws, client, loop = self._ws, self._client, self._loop
        if ws is None or client is None or not client.audio or loop is None:
            return None
        prepared = phone_clip(audio, suffix)
        if prepared is None:
            return None
        clip, fmt, duration_ms = prepared
        with self._cond:
            self._audio_seq = (self._audio_seq + 1) & 0xFFFF_FFFF
            seq = self._audio_seq
        header = AudioHeader(
            seq=seq,
            duration_ms=duration_ms,
            format=fmt,
            kind=AUDIO_KIND_COACH if kind in ("coach", "feedback") else AUDIO_KIND_CUE,
        )
        try:
            fut = asyncio.run_coroutine_threadsafe(
                ws.send(encode_audio(header, clip)), loop
            )
            fut.result(timeout=2.0)
        except Exception as exc:  # socket gone mid-send: let the Mac play it
            log.warning("audio clip to phone failed: %s", exc)
            return None
        return duration_ms / 1000.0

    def wait_for_client(
        self, timeout: float, abort: Optional[Callable[[], bool]] = None
    ) -> bool:
        """True once a phone has completed the hello handshake. Polls `abort` so
        an engine shutting down is not stuck here."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._client is None:
                if abort is not None and abort():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(0.1, remaining))
            return True

    def stats(self) -> dict:
        now = time.monotonic()
        with self._cond:
            fps, kbps = self._rate.read(now)
            client = self._client
            ws = self._ws
            latest = self._latest
            return {
                "connected": client is not None,
                "device": client.device if client else None,
                "remote": client.remote if client else None,
                "uplink_fps": round(fps, 1),
                "kbps": round(kbps, 1),
                "rtt_ms": round(ws.latency * 1000.0, 1) if ws is not None else None,
                "frames": self._frames_total,
                "bytes": self._bytes_total,
                "overwritten": self._overwritten,
                "last_frame_age_s": round(now - latest.recv_ts, 3) if latest else None,
            }


def _said_goodbye(ws: ServerConnection) -> bool:
    """True when the phone closed the connection itself with the app's goodbye
    (its Disconnect button). A network drop or a killed app sends no close frame."""
    close = ws.protocol.close_rcvd
    return close is not None and (close.code, close.reason) == GOODBYE


def _reason(text: str) -> str:
    """WebSocket close reasons are capped at 123 bytes of UTF-8."""
    data = text.encode("utf-8")[:120]
    return data.decode("utf-8", errors="ignore")


def _fmt_addr(addr) -> str:
    try:
        return f"{addr[0]}:{addr[1]}"
    except (TypeError, IndexError):
        return str(addr)


# ── process-wide singleton ─────────────────────────────────────────────────────

_GATEWAY: Optional[MobileGateway] = None
_GATEWAY_LOCK = threading.Lock()


def get_gateway(port: int = DEFAULT_PORT) -> MobileGateway:
    """The process's gateway, started on first use. It deliberately survives
    engine rebuilds; asking for a different port replaces it."""
    global _GATEWAY
    with _GATEWAY_LOCK:
        gw = _GATEWAY
        if gw is not None and gw.requested_port == port and gw.running:
            return gw
        if gw is not None:
            gw.close()
        _GATEWAY = MobileGateway(port).start()
        return _GATEWAY


def current_gateway() -> Optional[MobileGateway]:
    """The running singleton, or None — never creates one (for detach paths)."""
    with _GATEWAY_LOCK:
        return _GATEWAY if _GATEWAY is not None and _GATEWAY.running else None


def shutdown_gateway() -> None:
    global _GATEWAY
    with _GATEWAY_LOCK:
        if _GATEWAY is not None:
            _GATEWAY.close()
            _GATEWAY = None
