import json
from pathlib import Path

import pytest

from backend.harness.approvals import (
    ApprovalManager,
    ApprovalPending,
    ApprovalRecord,
    ApprovalRequest,
)
from backend.schemas.model import ToolCall


def test_audit_path_inside_workspace_is_refused(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()

    with pytest.raises(ValueError, match="outside workspace"):
        ApprovalManager(audit_path=ws / "audit.jsonl", workspace_root=ws)

    with pytest.raises(ValueError, match="outside workspace"):
        ApprovalManager(
            audit_path=ws / "nested" / ".." / "audit.jsonl",
            workspace_root=ws,
        )


def test_secrets_are_scrubbed_from_requests_records_and_audit_log(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    audit = tmp_path / "audit" / "approvals.jsonl"
    secrets = [
        "sk-live-secret-123",
        "tok_super_secret",
        "pw_hunter2",
        "Bearer xyz987",
    ]

    def responder(req: ApprovalRequest) -> ApprovalRecord:
        assert "sk-live-secret-123" not in json.dumps(req.args)
        assert req.args["api_key"] == "***"
        assert req.args["nested"]["token"] == "***"
        assert req.args["nested"]["password"] == "***"
        assert req.args["authorization"] == "***"
        return ApprovalRecord(
            request_id=req.request_id,
            tool=req.tool,
            decision="approve",
            decided_by="alice",
            decided_at="1999-01-01T00:00:00+00:00",
        )

    mgr = ApprovalManager(audit_path=audit, workspace_root=ws, responder=responder)
    call = ToolCall(
        id="c1",
        name="run",
        args={
            "cmd": "git push",
            "api_key": secrets[0],
            "nested": {"token": secrets[1], "password": secrets[2]},
            "authorization": secrets[3],
        },
    )
    res = mgr.request(call, run_id="run_1", agent="developer", step=1)
    assert res.ok is True

    raw_audit = audit.read_text(encoding="utf-8")
    for secret in secrets:
        assert secret not in raw_audit

    # Harness must overwrite responder-supplied decided_at with current UTC time
    rec = next(iter(mgr.records.values()))
    assert not rec.decided_at.startswith("1999-")


def test_audit_write_failure_fails_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    # Point audit_path under a regular file so __init__ sees non-existent path
    # and request() hits OSError when creating parent dir
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    bad_audit = blocker / "audit.jsonl"

    mgr = ApprovalManager(
        audit_path=bad_audit,
        workspace_root=ws,
        responder=lambda req: ApprovalRecord(
            request_id=req.request_id,
            tool=req.tool,
            decision="approve",
            decided_by="alice",
            decided_at="2026-01-01T00:00:00+00:00",
        ),
    )
    res = mgr.request(ToolCall(id="c1", name="run", args={"cmd": "git push"}))
    assert res.ok is False
    assert "fail-closed" in res.output


def test_responder_tampering_and_errors_fail_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    call = ToolCall(id="c1", name="run", args={"cmd": "git push"})

    # 1. Mismatched request_id
    mgr_mismatch = ApprovalManager(
        audit_path=tmp_path / "a1.jsonl",
        workspace_root=ws,
        responder=lambda req: ApprovalRecord(
            request_id="apr_spoofed",
            tool=req.tool,
            decision="approve",
            decided_by="alice",
            decided_at="2026-01-01T00:00:00+00:00",
        ),
    )
    res1 = mgr_mismatch.request(call)
    assert res1.ok is False
    assert "mismatched request_id" in res1.output

    # 2. Blank decided_by
    mgr_blank = ApprovalManager(
        audit_path=tmp_path / "a2.jsonl",
        workspace_root=ws,
        responder=lambda req: ApprovalRecord(
            request_id=req.request_id,
            tool=req.tool,
            decision="approve",
            decided_by="   ",
            decided_at="2026-01-01T00:00:00+00:00",
        ),
    )
    res2 = mgr_blank.request(call)
    assert res2.ok is False
    assert "fail-closed" in res2.output

    # 3. Responder raises
    def exploding_responder(_req: ApprovalRequest) -> ApprovalRecord:
        raise RuntimeError("boom")

    mgr_boom = ApprovalManager(
        audit_path=tmp_path / "a3.jsonl",
        workspace_root=ws,
        responder=exploding_responder,
    )
    res3 = mgr_boom.request(call)
    assert res3.ok is False
    assert "fail-closed" in res3.output


def test_out_of_band_record_decision_and_corrupt_audit_log(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    audit = tmp_path / "audit.jsonl"
    mgr = ApprovalManager(audit_path=audit, workspace_root=ws)

    with pytest.raises(ApprovalPending) as exc_info:
        mgr.request(ToolCall(id="c1", name="run", args={"cmd": "git push"}))
    req_id = exc_info.value.request.request_id

    with pytest.raises(ValueError, match="decided_by"):
        mgr.record_decision(req_id, decision="approve", decided_by="  ")

    rec = mgr.record_decision(req_id, decision="reject", decided_by="bob", note="no")
    assert rec.decision == "reject"

    # Duplicate decision refused
    with pytest.raises(ValueError, match="already has a recorded decision"):
        mgr.record_decision(req_id, decision="approve", decided_by="bob")

    # Unknown request_id refused
    with pytest.raises(ValueError, match="Unknown pending"):
        mgr.record_decision("apr_unknown", decision="approve", decided_by="bob")

    # Corrupt audit log fails closed on reload
    audit.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt approval audit log"):
        ApprovalManager(audit_path=audit, workspace_root=ws)
