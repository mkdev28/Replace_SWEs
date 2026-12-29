import json
import urllib.error

import pytest

from backend.harness.adapters.openai_compat import (
    AdapterError,
    ContextTooLongError,
    OpenAICompatibleAdapter,
    ServerError,
)


def test_server_error_on_5xx_timeout_and_network_after_retries() -> None:
    # 1. Persistent 502 -> retries then raises ServerError
    attempts_502 = 0

    def _t_502(url: str, headers: dict, payload: dict, timeout_s: float) -> tuple[int, str]:
        nonlocal attempts_502
        attempts_502 += 1
        return 502, json.dumps({"error": {"message": "bad gateway"}})

    adapter_502 = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test",
        transport=_t_502,
        max_retries=2,
        sleep=lambda _: None,
    )
    with pytest.raises(ServerError, match="HTTP 502"):
        adapter_502.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=128)
    assert attempts_502 == 3

    # 2. Persistent TimeoutError -> retries then raises ServerError
    attempts_to = 0

    def _t_to(url: str, headers: dict, payload: dict, timeout_s: float) -> tuple[int, str]:
        nonlocal attempts_to
        attempts_to += 1
        raise TimeoutError("timed out")

    adapter_to = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test",
        transport=_t_to,
        max_retries=1,
        sleep=lambda _: None,
    )
    with pytest.raises(ServerError, match="network/timeout"):
        adapter_to.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=128)
    assert attempts_to == 2

    # 3. Persistent URLError -> retries then raises ServerError
    attempts_net = 0

    def _t_net(url: str, headers: dict, payload: dict, timeout_s: float) -> tuple[int, str]:
        nonlocal attempts_net
        attempts_net += 1
        raise urllib.error.URLError("connection reset")

    adapter_net = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test",
        transport=_t_net,
        max_retries=1,
        sleep=lambda _: None,
    )
    with pytest.raises(ServerError, match="network/timeout"):
        adapter_net.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=128)
    assert attempts_net == 2


def test_context_too_long_error_on_400_and_413() -> None:
    for status in (400, 413):
        def _t_ctl(
            url: str, headers: dict, payload: dict, timeout_s: float, _s: int = status
        ) -> tuple[int, str]:
            return _s, json.dumps({"error": {"message": "context_length_exceeded"}})

        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="test",
            transport=_t_ctl,
            max_retries=2,
            sleep=lambda _: None,
        )
        with pytest.raises(ContextTooLongError, match="context too long"):
            adapter.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=128)

    # Other 400 remains plain AdapterError
    adapter_other = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test",
        transport=lambda u, h, p, t: (400, json.dumps({"error": {"message": "invalid model"}})),
        max_retries=0,
        sleep=lambda _: None,
    )
    with pytest.raises(AdapterError) as exc_info:
        adapter_other.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=128)
    assert not isinstance(exc_info.value, (ServerError, ContextTooLongError))
