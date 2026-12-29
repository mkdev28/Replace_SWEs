from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.schemas.events import Event, EventKind


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class JsonlEventLogger:
    """Append-only JSON Lines writer for harness run events (H5.7)."""

    def __init__(
        self,
        path: Path | str,
        *,
        run_id: str,
        project_id: str = "default",
        now_fn: Callable[[], str] = _utc_now_iso,
    ) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.project_id = project_id
        self._now_fn = now_fn
        self._current_step = 0
        if self.path.exists():
            self._position = sum(
                1
                for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        else:
            self._position = 0

    @property
    def position(self) -> int:
        """Number of events written to the log so far."""
        return self._position

    def emit(
        self,
        kind: EventKind | str,
        data: dict[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> Event:
        payload = dict(data) if data else {}
        if step is not None:
            self._current_step = step
        elif isinstance(payload.get("step"), int):
            self._current_step = payload["step"]

        event = Event(
            run_id=self.run_id,
            step=self._current_step,
            ts=self._now_fn(),
            project_id=self.project_id,
            kind=EventKind(kind),
            data=payload,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
            fh.flush()
        self._position += 1
        return event


def read_events(path: Path | str) -> list[Event]:
    """Read and validate all Event records from a JSON Lines file."""
    target = Path(path)
    if not target.exists():
        return []
    events: list[Event] = []
    with target.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            events.append(Event.model_validate_json(line))
    return events
