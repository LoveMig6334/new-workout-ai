"""Headless pipeline engine. No Streamlit, no OpenCV GUI — this is the object a
future streaming server wraps (see CLAUDE.md "streaming server for mobile
client"). The Streamlit UI in `src/webui/` is a pure consumer of EngineHandle."""

from engine.events import EventKind, EventLog, PipelineEvent

__all__ = ["EventKind", "EventLog", "PipelineEvent"]
