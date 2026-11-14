"""Server side of the Android thin client: the phone pushes camera frames over a
WebSocket, the engine reads them through `StreamCapture`, and the gateway pushes
routine state back. See docs/superpowers/specs/2026-11-09-android-thin-client-design.md.

Modules: `protocol` (pure wire format), `pairing` (URL/token/QR), `gateway`
(WebSocket server thread), `capture` (the engine-facing capture source), `sim`
(a Python phone simulator), `__main__` (`python -m mobile` preview).
No module here imports Streamlit or a model.
"""
