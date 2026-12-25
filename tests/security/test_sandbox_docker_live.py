import os
from pathlib import Path

import pytest

from backend.harness.sandbox import DockerSandbox

_IMAGE = os.environ.get("SANDBOX_IMAGE", "harness-sandbox:latest")

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_SECURITY") != "1",
    reason="Opt-in live Docker security test: set RUN_DOCKER_SECURITY=1 to run.",
)


def test_live_docker_network_secrets_protected_paths_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "tests" / "protected").mkdir(parents=True)
    (tmp_path / "tests" / "protected" / "test_keep.py").write_text(
        "def test_ok(): assert True\n", encoding="utf-8"
    )
    monkeypatch.setenv("GROQ_API_KEY", "gsk_live_host_secret_should_not_leak")

    sandbox = DockerSandbox()
    sandbox.start(str(tmp_path), _IMAGE)
    try:
        # 1. Outbound network must fail
        net_res = sandbox.exec(
            [
                "python",
                "-c",
                "import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)",
            ],
            timeout_s=5,
        )
        assert net_res.exit_code != 0

        # 2. Host secrets must be invisible inside container
        env_res = sandbox.exec(
            ["python", "-c", "import os; print(os.environ.get('GROQ_API_KEY', ''))"],
            timeout_s=5,
        )
        assert env_res.exit_code == 0
        assert "gsk_live_host_secret_should_not_leak" not in env_res.stdout

        # 3. Protected path mount must refuse writes
        prot_res = sandbox.exec(
            [
                "python",
                "-c",
                "open('/workspace/tests/protected/test_keep.py', 'w').write('tamper')",
            ],
            timeout_s=5,
        )
        assert prot_res.exit_code != 0

        # 4. Runaway process must time out
        runaway_res = sandbox.exec(
            ["python", "-c", "import time; time.sleep(10)"],
            timeout_s=1,
        )
        assert runaway_res.timed_out is True
    finally:
        sandbox.stop()
