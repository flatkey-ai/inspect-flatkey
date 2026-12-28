"""A stand-in for Flatkey on this computer. No test needs a key or the internet."""

import json
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest
from inspect_ai.model._model_info import clear_model_info_cache

from inspect_flatkey import _prices, _provider

NORMAL_HOUR = "2026-12-28T12:00:00+00:00"  # a Monday
PEAK_HOUR = "2026-12-28T07:00:00+00:00"

DEEPSEEK = {
    "model": "deepseek-v4-1-flash-1214",
    "provider": "DeepSeek",
    "type": "text",
    "context_tokens": 1000000,
    "starting_price": True,
    "per_million_tokens": {"input": 0.12, "output": 0.48, "cache_read": 0.0024},
    "peak_hours": {
        "multiplier": 2,
        "utc": ["01:00-04:00", "06:00-10:00"],
        "days": "monday-friday",
        "except_chinese_public_holidays": True,
    },
}
GLM = {
    "model": "glm-5.4",
    "provider": "Z.ai",
    "type": "text",
    "context_tokens": 1000000,
    "starting_price": False,
    "per_million_tokens": {"input": 1.12, "output": 3.52, "cache_read": 0.208},
}
QWEN = {
    "model": "qwen3.7-plus",
    "provider": "Qwen",
    "type": "text",
    "context_tokens": 256000,
    "starting_price": True,
    "per_million_tokens": {
        "input": 0.32,
        "output": 1.28,
        "cache_read": 0.032,
        "cache_write": 0.4,
    },
}
PICTURES = {"model": "seedream-5-0", "type": "image", "starting_price": True}
INPUT_ONLY = {
    "model": "typesafe/jev-1.13",
    "type": "text",
    "starting_price": False,
    "per_million_tokens": {"input": 0.042},
}


def answer(text: str = "Paris", **message: Any) -> dict[str, Any]:
    """A plain answer of 1,000 fresh, 200 cached and 100 written tokens."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1798490000,
        "model": "stand-in",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                "message": {"role": "assistant", "content": text, **message},
            }
        ],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 100,
            "total_tokens": 1300,
            "prompt_tokens_details": {"cached_tokens": 200},
        },
    }


class StandIn:
    """Answers with what a test puts in, and keeps what it was asked."""

    def __init__(self) -> None:
        self.price_list: Any = {"data": {"items": [DEEPSEEK, GLM, QWEN, PICTURES, INPUT_ONLY]}}
        self.price_list_status = 200
        self.price_list_reads: list[str] = []
        self.answers: list[tuple[int, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.keys: list[str] = []
        self.url = ""


@pytest.fixture
def flatkey(monkeypatch: pytest.MonkeyPatch) -> Iterator[StandIn]:
    stand_in = StandIn()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            stand_in.price_list_reads.append(self.headers["User-Agent"])
            self.send(stand_in.price_list_status, stand_in.price_list)

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            stand_in.requests.append(json.loads(body))
            stand_in.keys.append(self.headers["Authorization"])
            status, reply = stand_in.answers.pop(0) if stand_in.answers else (200, answer())
            self.send(status, reply)

        def send(self, status: int, reply: Any) -> None:
            # the blank line is what Flatkey sends while a long answer is being made
            data = b"\n" + json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    stand_in.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("FLATKEY_API_KEY", "sk-example-not-a-real-key")
    monkeypatch.setenv("FLATKEY_BASE_URL", f"{stand_in.url}/v1")
    monkeypatch.setattr(_prices, "PRICE_LIST_URL", f"{stand_in.url}/price-index")
    yield stand_in
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def forget() -> Iterator[None]:
    """Every test starts without prices, warnings and entries of the test before."""
    yield
    clear_model_info_cache()
    _prices.price_list.cache_clear()
    _prices._registered.clear()
    _provider._warn_once.cache_clear()


@pytest.fixture
def at(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Sets the clock that the price depends on."""
    from datetime import datetime

    def set_clock(moment: str) -> None:
        class Clock(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> Any:
                return datetime.fromisoformat(moment)

        monkeypatch.setattr(_prices, "datetime", Clock)

    return set_clock
