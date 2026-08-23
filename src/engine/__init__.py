"""Headless pipeline engine. No Streamlit, no OpenCV GUI — this is the object a
future streaming server wraps (see CLAUDE.md "streaming server for mobile
client"). The Streamlit UI in `src/webui/` is a pure consumer of EngineHandle."""

from typing import Protocol

from engine.engine import EngineConfig, EngineDeps, PipelineEngine, default_deps
from engine.events import EventKind, EventLog, PipelineEvent
from engine.state import EngineSnapshot


class EngineHandle(Protocol):
    """What the Streamlit UI is allowed to know about the pipeline."""

    config: EngineConfig

    def start(self) -> None: ...
    def begin_routine(self) -> None: ...
    def stop(self) -> None: ...
    def snapshot(self) -> EngineSnapshot: ...
    def events_since(self, seq: int) -> list: ...
    def metrics(self): ...
    def session(self): ...
    def timeline(self) -> tuple: ...
    def clips(self) -> tuple: ...


__all__ = [
    "EngineConfig",
    "EngineDeps",
    "EngineHandle",
    "EngineSnapshot",
    "EventKind",
    "EventLog",
    "PipelineEngine",
    "PipelineEvent",
    "default_deps",
]
