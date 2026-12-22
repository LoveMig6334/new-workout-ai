"""Per-run artifact directory.

Every session writes a self-describing folder under `runs/` so a demo can be
reviewed (and replayed by the Log page) after the fact:

    runs/2026-08-23T14-05-12/
      manifest.json   events.jsonl   metrics.csv   audio/
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

_ID_FORMAT = "%Y-%m-%dT%H-%M-%S"


@dataclass(frozen=True)
class SessionPaths:
    root: Path
    session_id: str

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def events_path(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def metrics_path(self) -> Path:
        return self.root / "metrics.csv"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @classmethod
    def create(
        cls,
        runs_dir: Path | str,
        session_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> "SessionPaths":
        """`now` is injectable so tests get a deterministic session id."""
        sid = session_id or (now or datetime.now()).strftime(_ID_FORMAT)
        root = Path(runs_dir) / sid
        (root / "audio").mkdir(parents=True, exist_ok=True)
        return cls(root=root, session_id=sid)

    def next(self) -> "SessionPaths":
        """A fresh session beside this one."""
        base = sid = datetime.now().strftime(_ID_FORMAT)
        n = 1
        while (self.root.parent / sid).exists():  # two within one second
            n += 1
            sid = f"{base}-{n}"
        return SessionPaths.create(self.root.parent, session_id=sid)

    def write_manifest(self, data: dict) -> None:
        self.manifest_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def read_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def list_sessions(runs_dir: Path | str) -> list["SessionPaths"]:
        """Every session directory under `runs_dir`, newest id first."""
        base = Path(runs_dir)
        if not base.is_dir():
            return []
        found = [
            SessionPaths(root=p, session_id=p.name)
            for p in base.iterdir()
            if p.is_dir() and (p / "audio").is_dir()
        ]
        return sorted(found, key=lambda s: s.session_id, reverse=True)
