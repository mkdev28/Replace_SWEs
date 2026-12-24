"""Human approval gate and external append-only audit log (H5.4)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.harness.context.trim import trim_output
from backend.schemas.model import ToolCall
from backend.schemas.tool import ToolResult

_SECRET_KEY_PARTS = ("api_key", "token", "secret", "password", "authorization", "credential")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def scrub_args(args: dict[str, Any]) -> dict[str, Any]:
    """Redact secret-like keys and trim long string values before logging."""
    sanitized: dict[str, Any] = {}
    for key, value in args.items():
        lower_key = str(key).lower()
        if any(part in lower_key for part in _SECRET_KEY_PARTS):
            sanitized[key] = "***"
        elif isinstance(value, dict):
            sanitized[key] = scrub_args(value)
        elif isinstance(value, str):
            sanitized[key] = trim_output(value, head_chars=200, tail_chars=200)
        else:
            sanitized[key] = value
    return sanitized


def _emit(events: Any, kind: str, data: dict[str, Any]) -> None:
    if events is None:
        return
    if callable(events):
        events(kind, data)
    elif hasattr(events, "emit"):
        events.emit(kind, data)


class ApprovalRequest(BaseModel):
    """Recorded request emitted when policy returns action='ask'."""

    request_id: str = Field(min_length=1)
    run_id: str = ""
    project_id: str = ""
    step: int = 0
    agent: str = ""
    tool: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    requested_at: str = Field(min_length=1)


class ApprovalRecord(BaseModel):
    """Recorded human decision for a pending approval request."""

    request_id: str = Field(min_length=1)
    run_id: str = ""
    project_id: str = ""
    step: int = 0
    agent: str = ""
    tool: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    decision: Literal["approve", "reject"]
    decided_by: str = Field(min_length=1)
    decided_at: str = Field(min_length=1)
    note: str = ""


class ApprovalPending(RuntimeError):
    """Raised when an approval is required and no interactive responder is attached."""

    def __init__(self, request: ApprovalRequest) -> None:
        self.request = request
        super().__init__(f"Approval pending: {request.request_id} for tool '{request.tool}'")


ApprovalResponder = Callable[[ApprovalRequest], ApprovalRecord]


class ApprovalManager:
    """Manages ask pauses, external JSONL audit logging, pending reloads, and fail-closed checks."""

    def __init__(
        self,
        *,
        events: Any = None,
        audit_path: str | Path | None = None,
        workspace_root: str | Path | None = None,
        project_id: str = "",
        responder: ApprovalResponder | None = None,
    ) -> None:
        self._events = events
        self._project_id = project_id
        self._responder = responder
        self._audit_path: Path | None = Path(audit_path).resolve(strict=False) if audit_path else None
        self._pending: dict[str, ApprovalRequest] = {}
        self._records: dict[str, ApprovalRecord] = {}

        if workspace_root is not None:
            self.validate_audit_path(workspace_root)

        if self._audit_path is not None and self._audit_path.exists():
            self._load_audit_log()

    @property
    def audit_path(self) -> Path | None:
        return self._audit_path

    @property
    def pending_requests(self) -> dict[str, ApprovalRequest]:
        return dict(self._pending)

    @property
    def records(self) -> dict[str, ApprovalRecord]:
        return dict(self._records)

    def validate_audit_path(self, workspace_root: str | Path) -> None:
        """Refuse any audit log path that resolves inside the agent workspace."""
        if self._audit_path is None:
            return
        ws_resolved = Path(workspace_root).resolve(strict=False)
        audit_resolved = self._audit_path.resolve(strict=False)
        if audit_resolved == ws_resolved or audit_resolved.is_relative_to(ws_resolved):
            raise ValueError(
                f"audit_path must be outside workspace '{ws_resolved}': got '{audit_resolved}'"
            )

    def _load_audit_log(self) -> None:
        assert self._audit_path is not None
        text = self._audit_path.read_text(encoding="utf-8")
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt approval audit log at line {line_no}: {exc}") from exc
            rec_type = entry.get("record_type")
            payload = {k: v for k, v in entry.items() if k != "record_type"}
            if rec_type == "request":
                req = ApprovalRequest.model_validate(payload)
                if req.request_id not in self._records:
                    self._pending[req.request_id] = req
            elif rec_type == "decision":
                rec = ApprovalRecord.model_validate(payload)
                self._records[rec.request_id] = rec
                self._pending.pop(rec.request_id, None)
            else:
                raise ValueError(
                    f"Unknown record_type {rec_type!r} in approval audit log at line {line_no}"
                )

    def _append_audit(self, record_type: Literal["request", "decision"], model: BaseModel) -> None:
        if self._audit_path is None:
            return
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"record_type": record_type, **model.model_dump()}
        line = json.dumps(entry, sort_keys=True) + "\n"
        with self._audit_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)

    def _validate_decided_by(self, decided_by: Any) -> str:
        if not isinstance(decided_by, str) or not decided_by.strip():
            raise ValueError("decided_by must be a non-empty string")
        return decided_by.strip()

    def _build_record(
        self,
        req: ApprovalRequest,
        *,
        decision: Any,
        decided_by: Any,
        note: str = "",
    ) -> ApprovalRecord:
        if decision not in ("approve", "reject"):
            raise ValueError(f"Invalid approval decision: {decision!r}")
        approver = self._validate_decided_by(decided_by)
        # Harness always stamps decided_at; callers and responders cannot override it.
        return ApprovalRecord(
            request_id=req.request_id,
            run_id=req.run_id,
            project_id=req.project_id,
            step=req.step,
            agent=req.agent,
            tool=req.tool,
            args=dict(req.args),
            decision=decision,
            decided_by=approver,
            decided_at=_utc_now_iso(),
            note=str(note),
        )

    def request(
        self,
        call: ToolCall,
        *,
        run_id: str = "",
        agent: str = "",
        reason: str = "",
        project_id: str = "",
        step: int = 0,
    ) -> ToolResult:
        """Handle a policy 'ask' decision; raises ApprovalPending if unattended."""
        req = ApprovalRequest(
            request_id=f"apr_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            project_id=project_id or self._project_id,
            step=step,
            agent=agent,
            tool=call.name,
            args=scrub_args(call.args),
            reason=reason,
            requested_at=_utc_now_iso(),
        )
        try:
            self._append_audit("request", req)
        except Exception as exc:  # noqa: BLE001 - fail closed on audit persistence failure
            _emit(
                self._events,
                "error",
                {
                    "stage": "approval_audit_write",
                    "request_id": req.request_id,
                    "project_id": req.project_id,
                    "step": req.step,
                    "error": str(exc),
                },
            )
            return ToolResult(
                ok=False,
                output=f"Approval denied (fail-closed): failed to write audit log: {exc}",
            )

        self._pending[req.request_id] = req
        _emit(self._events, "permission_asked", req.model_dump())

        if self._responder is None:
            raise ApprovalPending(req)

        try:
            raw_record = self._responder(req)
            if not isinstance(raw_record, ApprovalRecord):
                raise TypeError("responder must return an ApprovalRecord")
            if raw_record.request_id != req.request_id:
                raise ValueError(
                    f"responder returned mismatched request_id '{raw_record.request_id}'"
                )
            record = self._build_record(
                req,
                decision=raw_record.decision,
                decided_by=raw_record.decided_by,
                note=raw_record.note,
            )
            self._append_audit("decision", record)
        except Exception as exc:  # noqa: BLE001 - fail closed on any responder/audit error
            _emit(
                self._events,
                "error",
                {
                    "stage": "approval_responder",
                    "request_id": req.request_id,
                    "project_id": req.project_id,
                    "step": req.step,
                    "error": str(exc),
                },
            )
            return ToolResult(
                ok=False,
                output=f"Approval denied (fail-closed): {exc}",
            )

        self._records[record.request_id] = record
        self._pending.pop(record.request_id, None)
        _emit(self._events, "permission_decided", record.model_dump())

        if record.decision == "approve":
            return ToolResult(
                ok=True,
                output=f"Approved by {record.decided_by} at {record.decided_at}",
            )
        return ToolResult(
            ok=False,
            output=f"Rejected by {record.decided_by} at {record.decided_at}: {record.note or 'rejected'}",
        )

    def record_decision(
        self,
        request_id: str,
        *,
        decision: Literal["approve", "reject"],
        decided_by: str,
        note: str = "",
    ) -> ApprovalRecord:
        """Resolve a pending approval request out-of-band; refuses duplicates."""
        self._validate_decided_by(decided_by)
        if request_id in self._records:
            raise ValueError(f"Approval request '{request_id}' already has a recorded decision")
        req = self._pending.get(request_id)
        if req is None:
            raise ValueError(f"Unknown pending approval request: '{request_id}'")

        record = self._build_record(req, decision=decision, decided_by=decided_by, note=note)
        self._append_audit("decision", record)
        self._records[request_id] = record
        self._pending.pop(request_id, None)
        _emit(self._events, "permission_decided", record.model_dump())
        return record
