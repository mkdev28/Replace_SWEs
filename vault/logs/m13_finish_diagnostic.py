"""Capture one M13 finish failure and replay it with/without GPT-OSS reasoning.

Diagnostic helper only. Run from the repository root with GROQ_API_KEY set.
The artifact excludes authorization headers and is written under vault/logs/.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.harness.adapters.openai_compat import OpenAICompatibleAdapter
from backend.harness.loop.first_runs import (
    DEFAULT_GROQ_BASE_URL,
    _ToolValidationRepairAdapter,
    _default_raw_http,
    make_rate_limit_transport,
    run_eval_task,
)


def _error_details(body: str) -> tuple[str, str]:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return "", ""
    error = parsed.get("error", {}) if isinstance(parsed, dict) else {}
    if not isinstance(error, dict):
        return "", ""
    return str(error.get("code", "")), str(error.get("message", ""))


def _response_summary(status: int, body: str) -> dict[str, Any]:
    result: dict[str, Any] = {"http_status": status, "body": body}
    if status < 400:
        try:
            data = json.loads(body)
            choices = data.get("choices", [])
            result["choices"] = choices
        except json.JSONDecodeError:
            pass
    else:
        code, message = _error_details(body)
        result["error_code"] = code
        result["error_message"] = message
        try:
            data = json.loads(body)
            error = data.get("error", {})
            if isinstance(error, dict):
                result["failed_generation"] = error.get("failed_generation")
        except json.JSONDecodeError:
            pass
    return result


def _replay(payload: dict[str, Any], api_key: str, base_url: str) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "M13-Harness/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8", errors="replace")
            return _response_summary(int(response.status), body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return _response_summary(int(exc.code), body)


def _add_original_reasoning(
    payload: dict[str, Any], records: list[dict[str, Any]]
) -> tuple[dict[str, Any], int]:
    reasoning_by_ids: dict[tuple[str, ...], str] = {}
    for record in records:
        response = record.get("response", {})
        if int(response.get("http_status", 0)) >= 400:
            continue
        try:
            data = json.loads(response.get("body", ""))
        except json.JSONDecodeError:
            continue
        for choice in data.get("choices", []):
            message = choice.get("message", {})
            reasoning = message.get("reasoning")
            tool_calls = message.get("tool_calls", [])
            ids = tuple(str(call.get("id", "")) for call in tool_calls)
            if reasoning and ids and all(ids):
                reasoning_by_ids[ids] = str(reasoning)

    variant = copy.deepcopy(payload)
    added = 0
    for message in variant.get("messages", []):
        calls = message.get("tool_calls", [])
        ids = tuple(str(call.get("id", "")) for call in calls)
        reasoning = reasoning_by_ids.get(ids) if ids and all(ids) else None
        if message.get("role") == "assistant" and reasoning and "reasoning" not in message:
            message["reasoning"] = reasoning
            added += 1
    return variant, added


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=("fix-cache-003", "fix-discount-002", "fix-pagination-001"),
        default="fix-cache-003",
    )
    parser.add_argument("--model", default="strong-planner")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set GROQ_API_KEY in this PowerShell session first.")

    records: list[dict[str, Any]] = []

    def capture_raw_http(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> tuple[int, dict[str, str], str]:
        status, response_headers, body = _default_raw_http(
            url, headers, payload, timeout_s
        )
        records.append(
            {
                "request": {
                    "url": url,
                    "headers": {
                        key: value
                        for key, value in headers.items()
                        if key.lower() != "authorization"
                    },
                    "payload": copy.deepcopy(payload),
                },
                "response": _response_summary(status, body),
            }
        )
        return status, response_headers, body

    transport = make_rate_limit_transport(
        max_429_retries=3,
        raw_http=capture_raw_http,
    )
    raw_adapter = OpenAICompatibleAdapter(
        base_url=DEFAULT_GROQ_BASE_URL,
        api_key=api_key,
        max_retries=0,
        transport=transport,
    )
    adapter = _ToolValidationRepairAdapter(raw_adapter)

    run_result = run_eval_task(
        args.task,
        model_alias=args.model,
        adapter=adapter,
        log_dir=Path(".harness_logs"),
    )
    failures = [
        record
        for record in records
        if int(record["response"].get("http_status", 0)) == 400
        and record["response"].get("error_code") == "tool_use_failed"
    ]

    artifact: dict[str, Any] = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "task_id": args.task,
        "model_alias": run_result.model_alias,
        "model_id": run_result.model_id,
        "run_status": run_result.status,
        "run_reason": run_result.reason,
        "records": records,
    }

    if failures:
        failing = failures[-1]
        baseline = copy.deepcopy(failing["request"]["payload"])
        variant_a, reasoning_added = _add_original_reasoning(baseline, records)
        variant_b = copy.deepcopy(baseline)
        variant_b["messages"] = [
            {key: value for key, value in message.items() if key != "reasoning"}
            for message in variant_b.get("messages", [])
        ]
        artifact["baseline_failure"] = failing["response"]
        artifact["variant_a_reasoning_preserved"] = {
            "reasoning_fields_added": reasoning_added,
            "request_payload": variant_a,
            "response": _replay(variant_a, api_key, DEFAULT_GROQ_BASE_URL),
        }
        artifact["variant_b_reasoning_omitted"] = {
            "request_payload": variant_b,
            "response": _replay(variant_b, api_key, DEFAULT_GROQ_BASE_URL),
        }
    else:
        artifact["replay_note"] = (
            "No HTTP 400 tool_use_failed response occurred in this targeted run; "
            "no replay was sent."
        )

    out_dir = Path("vault/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"M13-finish-diagnostic-{stamp}.json"
    out_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    print(f"task={args.task} model={run_result.model_id} status={run_result.status}")
    print(f"captured_requests={len(records)} provider_400s={len(failures)}")
    if failures:
        print(f"reasoning_fields_added_to_variant_a={reasoning_added}")
        print(
            "variant_a_status="
            f"{artifact['variant_a_reasoning_preserved']['response']['http_status']}"
        )
        print(
            "variant_b_status="
            f"{artifact['variant_b_reasoning_omitted']['response']['http_status']}"
        )
    else:
        print(artifact["replay_note"])
    print(f"artifact={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
