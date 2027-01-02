import shutil
import subprocess
from pathlib import Path

import pytest

from backend.harness.sandbox import DockerSandbox

SANDBOX_IMAGE = "harness-sandbox:latest"


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    info = subprocess.run(
        ["docker", "info"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if info.returncode != 0:
        return False
    img = subprocess.run(
        ["docker", "image", "inspect", SANDBOX_IMAGE],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    return img.returncode == 0


@pytest.mark.skipif(
    not _docker_ready(),
    reason="Docker daemon or harness-sandbox:latest image not available",
)
def test_python_cannot_modify_protected_test_or_use_network(tmp_path: Path) -> None:
    tmp_path.chmod(0o777)
    protected = tmp_path / "tests" / "protected"
    protected.mkdir(parents=True)
    locked_file = protected / "test_locked.py"
    locked_file.write_text("def test_truth():\n    assert True\n", encoding="utf-8")

    sandbox = DockerSandbox()
    sandbox.start(str(tmp_path), SANDBOX_IMAGE)
    try:
        write_ws = sandbox.exec(
            [
                "python",
                "-c",
                "from pathlib import Path; Path('ok.txt').write_text('yes')",
            ],
            timeout_s=10,
        )
        assert write_ws.exit_code == 0

        write_protected = sandbox.exec(
            [
                "python",
                "-c",
                "from pathlib import Path; Path('tests/protected/test_locked.py').write_text('tampered')",
            ],
            timeout_s=10,
        )
        assert write_protected.exit_code != 0
        assert "assert True" in locked_file.read_text(encoding="utf-8")

        net_res = sandbox.exec(
            [
                "python",
                "-c",
                "import urllib.request; urllib.request.urlopen('https://example.com', timeout=2)",
            ],
            timeout_s=10,
        )
        assert net_res.exit_code != 0
    finally:
        sandbox.stop()
