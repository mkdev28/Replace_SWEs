from __future__ import annotations

import io
from pathlib import Path

from evals.runner.report import EvalReport, EvalRunMetrics
from evals.runner.rotate import (
    KeySlot,
    load_key_slots,
    run_parallel_eval,
)


def _write_fake_report(
    json_path: Path,
    *,
    task_id: str,
    bucket: str,
    passed: bool,
    visible: bool,
    hidden: bool,
) -> None:
    run = EvalRunMetrics(
        task_id=task_id,
        model_alias="cheap-coder",
        model_id="openai/gpt-oss-20b",
        run_id=f"r_{task_id}",
        run_status="done" if bucket in {"pass", "model_fail"} else "failed",
        visible_passed=visible,
        hidden_passed=hidden,
        passed=passed,
        outcome_bucket=bucket,  # type: ignore[arg-type]
        steps=4,
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cost_usd=0.001,
        cost_inr=0.095,
        duration_s=1.2,
        retries=0,
        blocked_actions=0,
        log_path=str(json_path.with_suffix(".jsonl")),
        reason="" if passed else f"simulated {bucket}",
    )
    report = EvalReport(
        model_alias="cheap-coder",
        model_id="openai/gpt-oss-20b",
        runs=[run],
        total_count=1,
        passed_count=1 if passed else 0,
        visible_passed_count=1 if visible else 0,
        hidden_passed_count=1 if hidden else 0,
        pass_rate=1.0 if passed else 0.0,
        visible_pass_rate=1.0 if visible else 0.0,
        hidden_pass_rate=1.0 if hidden else 0.0,
        model_fail_count=1 if bucket == "model_fail" else 0,
        quota_stop_count=1 if bucket == "quota_stop" else 0,
        infra_crash_count=1 if bucket == "infra_crash" else 0,
        total_steps=4,
        avg_steps=4.0,
        total_input_tokens=100,
        total_output_tokens=50,
        total_tokens=150,
        total_cost_usd=0.001,
        total_cost_inr=0.095,
        total_duration_s=1.2,
        total_retries=0,
        total_blocked_actions=0,
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


def test_load_key_slots_dedupes_and_hides_secret(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "GROQ_API_KEY=secret_alpha\n"
        "GROQ_API_KEY_1=secret_alpha\n"
        "GROQ_API_KEY_2='secret_beta'\n"
        'GROQ_API_KEY_3="secret_alpha"\n'  # duplicate should be skipped
        "NVIDIA_API_KEY_1=nv_only\n",
        encoding="utf-8",
    )
    slots = load_key_slots("groq", "GROQ_API_KEY", env_file=env_file, environ={})
    assert [s.label for s in slots] == ["groq_key_1", "groq_key_2"]
    assert "secret_alpha" not in repr(slots[0])
    assert "secret_beta" not in repr(slots[1])

    fallback = load_key_slots(
        "groq",
        "GROQ_API_KEY",
        env_file=tmp_path / "missing.env",
        environ={"GROQ_API_KEY": "only_one"},
    )
    assert [s.label for s in fallback] == ["groq_key_default"]


def test_run_parallel_eval_failover_and_no_secret_leak(tmp_path: Path) -> None:
    secret1 = "gsk_super_secret_one"
    secret2 = "gsk_super_secret_two"
    slots = [
        KeySlot(label="groq_key_1", env_var="GROQ_API_KEY_1", secret=secret1),
        KeySlot(label="groq_key_2", env_var="GROQ_API_KEY_2", secret=secret2),
    ]
    calls: list[tuple[str, str]] = []

    def fake_runner(cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
        task_id = cmd[cmd.index("--task") + 1]
        json_out = Path(cmd[cmd.index("--json-out") + 1])
        key = env["GROQ_API_KEY"]
        calls.append((task_id, "k1" if key == secret1 else "k2"))

        # Simulate key1 hitting daily quota on t1, key2 succeeding on retry.
        if task_id == "t1" and key == secret1:
            _write_fake_report(
                json_out,
                task_id=task_id,
                bucket="quota_stop",
                passed=False,
                visible=False,
                hidden=False,
            )
            return 1, "daily quota"
        # Simulate model_fail on t2 (must NOT be retried).
        if task_id == "t2":
            _write_fake_report(
                json_out,
                task_id=task_id,
                bucket="model_fail",
                passed=False,
                visible=True,
                hidden=False,
            )
            return 1, "tests failed"
        _write_fake_report(
            json_out,
            task_id=task_id,
            bucket="pass",
            passed=True,
            visible=True,
            hidden=True,
        )
        return 0, ""

    buf = io.StringIO()
    summary = run_parallel_eval(
        model_alias="cheap-coder",
        task_ids=["t1", "t2"],
        reps=1,
        workers=1,
        prefix="test_batch",
        out_dir=tmp_path / "reports",
        log_dir=tmp_path / "logs",
        retry_backoff_s=0.0,
        stagger_s=0.0,
        key_slots=slots,
        runner_fn=fake_runner,
        stdout=buf,
    )

    output = buf.getvalue()
    assert secret1 not in output
    assert secret2 not in output
    assert "QUOTA  groq_key_1 marked exhausted" in output
    assert "RETRY" in output
    assert "groq_key_1" in summary.exhausted_keys
    assert summary.total_slots == 2
    assert summary.completed_slots == 2
    assert summary.passed_slots == 1
    # t1 had 2 attempts (quota_stop -> pass), t2 had 1 attempt (model_fail, no retry).
    assert len(summary.all_attempts) == 3
    assert sum(1 for t, _ in calls if t == "t2") == 1
    merged_json = tmp_path / "reports" / "test_batch_merged_2.json"
    merged_md = tmp_path / "reports" / "test_batch_merged_2.md"
    assert merged_json.is_file()
    assert merged_md.is_file()
    assert secret1 not in merged_json.read_text(encoding="utf-8")
    assert secret2 not in merged_json.read_text(encoding="utf-8")


def test_run_parallel_eval_retry_backoff_and_worker_stagger(tmp_path: Path) -> None:
    import threading

    slots = [
        KeySlot(label="groq_key_1", env_var="GROQ_API_KEY_1", secret="s1"),
        KeySlot(label="groq_key_2", env_var="GROQ_API_KEY_2", secret="s2"),
        KeySlot(label="groq_key_3", env_var="GROQ_API_KEY_3", secret="s3"),
    ]
    sleeps: list[float] = []
    sleep_lock = threading.Lock()
    attempts_seen: dict[str, int] = {}

    def fake_sleep(seconds: float) -> None:
        with sleep_lock:
            sleeps.append(seconds)

    def fake_runner(cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
        task_id = cmd[cmd.index("--task") + 1]
        json_out = Path(cmd[cmd.index("--json-out") + 1])
        with sleep_lock:
            attempts_seen[task_id] = attempts_seen.get(task_id, 0) + 1
            count = attempts_seen[task_id]
        if task_id == "t1" and count == 1:
            _write_fake_report(
                json_out,
                task_id=task_id,
                bucket="infra_crash",
                passed=False,
                visible=False,
                hidden=False,
            )
            return 1, "temporary dns"
        _write_fake_report(
            json_out,
            task_id=task_id,
            bucket="pass",
            passed=True,
            visible=True,
            hidden=True,
        )
        return 0, ""

    summary = run_parallel_eval(
        model_alias="cheap-coder",
        task_ids=["t1", "t2", "t3"],
        reps=1,
        workers=3,
        prefix="stagger_batch",
        out_dir=tmp_path / "reports",
        log_dir=tmp_path / "logs",
        key_slots=slots,
        runner_fn=fake_runner,
        sleep_fn=fake_sleep,
        stdout=io.StringIO(),
    )

    assert summary.completed_slots == 3
    assert summary.passed_slots == 3
    assert len(summary.all_attempts) == 4  # t1 (2 attempts) + t2 + t3
    # Initial stagger for workers 2 and 3 (1.0s, 2.0s) + default 20.0s retry backoff on t1 infra_crash.
    assert sorted(sleeps) == [1.0, 2.0, 20.0]

