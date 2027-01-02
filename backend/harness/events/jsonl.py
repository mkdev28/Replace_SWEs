from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.schemas.events import Event, EventKind


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _repair_trailing_incomplete_line(path: Path) -> None:
    """Truncate a corrupt/partial trailing JSONL line or ensure trailing newline before append."""
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("rb+") as fh:
        raw = fh.read()
        if not raw:
            return
        lines = raw.splitlines(keepends=True)
        # Drop any trailing blank lines when inspecting the last actual record.
        end_idx = len(lines)
        while end_idx > 0 and not lines[end_idx - 1].strip():
            end_idx -= 1
        if end_idx == 0:
            if not raw.endswith(b"\n"):
                fh.seek(0, 2)
                fh.write(b"\n")
                fh.flush()
            return
        last_line = lines[end_idx - 1]
        try:
            Event.model_validate_json(last_line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            truncate_to = sum(len(chunk) for chunk in lines[: end_idx - 1])
            fh.seek(truncate_to)
            fh.truncate()
            if truncate_to > 0 and not lines[end_idx - 2].endswith(b"\n"):
                fh.write(b"\n")
            fh.flush()
            return
        if not raw.endswith(b"\n"):
            fh.seek(0, 2)
            fh.write(b"\n")
            fh.flush()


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
        self._checked_tail = False
        if self.path.exists():
            self._position = sum(
                1
                for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines()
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
        if not self._checked_tail:
            _repair_trailing_incomplete_line(self.path)
            self._checked_tail = True
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
            fh.flush()
        self._position += 1
        return event


def read_events(path: Path | str) -> list[Event]:
    """Read and validate Event records from JSONL, tolerating a truncated last line."""
    target = Path(path)
    if not target.exists():
        return []
    lines = [line.strip() for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    events: list[Event] = []
    last_idx = len(lines) - 1
    for idx, line in enumerate(lines):
        try:
            events.append(Event.model_validate_json(line))
        except ValueError:
            if idx == last_idx:
                break
            raise
    return events
