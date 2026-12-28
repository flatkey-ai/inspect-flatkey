import asyncio
import json

import pytest
from conftest import NORMAL_HOUR, PEAK_HOUR, answer
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig, get_model, get_model_info
from inspect_ai.scorer import includes
from inspect_ai.solver import generate, use_tools
from inspect_ai.tool import tool

CAPITAL = Sample(input="What is the capital of France?", target="Paris")


def model(name, config=None):
    """A model of its own for every test. A real failure must not be retried for ever."""
    config = GenerateConfig(max_retries=1).merge(config or GenerateConfig())
    return get_model(name, config=config, memoize=False)


def ask(name, config=None):
    async def call():
        async with model(name, config) as asked:
            return await asked.generate("What is the capital of France?")

    return asyncio.run(call())


def run(tmp_path, name, solver=None, cost_limit=None):
    task = Task(dataset=[CAPITAL], solver=solver or generate(), scorer=includes())
    asked = model(name) if isinstance(name, str) else name
    [log] = eval(task, model=asked, cost_limit=cost_limit, log_dir=str(tmp_path), display="none")
    return log


@tool
def population():
    async def execute(city: str) -> str:
        """Looks up how many people live in a city.

        Args:
            city: Name of the city.
        """
        return f"{city}: 2,100,000"

    return execute


def test_the_call_goes_to_flatkey_with_the_key(flatkey):
    output = ask("flatkey/glm-5.4")
    assert output.completion == "Paris"
    assert flatkey.requests[0]["model"] == "glm-5.4"
    assert "stream" not in flatkey.requests[0]
    assert flatkey.keys == ["Bearer sk-example-not-a-real-key"]


def test_the_address_is_flatkeys_own(flatkey, monkeypatch):
    monkeypatch.delenv("FLATKEY_BASE_URL")
    assert str(model("flatkey/glm-5.4").api.client.base_url) == "https://router.flatkey.ai/v1/"


def test_a_missing_key_is_named(flatkey, monkeypatch):
    monkeypatch.delenv("FLATKEY_API_KEY")
    with pytest.raises(Exception, match="FLATKEY_API_KEY"):
        model("flatkey/glm-5.4")


def test_the_context_window_is_known_before_the_first_call(flatkey):
    assert get_model_info("flatkey/qwen3.7-plus").input_tokens == 256000
    assert flatkey.requests == []


def test_a_model_that_is_not_in_the_list_works_without_a_price(flatkey, tmp_path):
    log = run(tmp_path, "flatkey/brand-new-model")
    assert log.status == "success"
    assert log.stats.model_usage["flatkey/brand-new-model"].total_cost is None


@pytest.mark.parametrize(("hour", "factor"), [(NORMAL_HOUR, 1), (PEAK_HOUR, 2)])
def test_the_log_shows_the_cost(flatkey, tmp_path, at, hour, factor):
    at(hour)
    log = run(tmp_path, "flatkey/deepseek-v4-1-flash-1214")
    usage = log.stats.model_usage["flatkey/deepseek-v4-1-flash-1214"]
    assert (usage.input_tokens, usage.input_tokens_cache_read) == (1000, 200)
    dollars = (1000 * 0.12 + 200 * 0.0024 + 100 * 0.48) / 1_000_000
    assert usage.total_cost == pytest.approx(dollars * factor)


def test_an_answer_that_ends_in_the_next_hour_costs_the_price_of_that_hour(flatkey, tmp_path, at):
    at(NORMAL_HOUR)
    asked = model("flatkey/deepseek-v4-1-flash-1214")
    at(PEAK_HOUR)
    log = run(tmp_path, asked)
    usage = log.stats.model_usage["flatkey/deepseek-v4-1-flash-1214"]
    assert usage.total_cost == pytest.approx(2 * (120 + 0.48 + 48) / 1_000_000)


def test_a_cost_limit_ends_the_sample(flatkey, tmp_path):
    steps = [generate(), generate(), generate()]
    log = run(tmp_path, "flatkey/glm-5.4", solver=steps, cost_limit=0.002)
    # one call costs $0.0015136, so the second one crosses the limit
    assert len(flatkey.requests) == 2
    assert log.samples[0].limit.type == "cost"


def test_long_prompts_are_mentioned_once(flatkey, caplog):
    model("flatkey/qwen3.7-plus")
    model("flatkey/qwen3.7-plus")
    model("flatkey/glm-5.4")
    model("flatkey/deepseek-v4-1-flash-1214")
    [record] = caplog.records
    assert record.message.startswith("qwen3.7-plus costs more per token when a prompt is long.")


@pytest.mark.parametrize(
    ("name", "asked", "sent"),
    [
        ("deepseek-v4-1-flash-1214", "none", "none"),
        ("deepseek-v4-1-flash-1214", "minimal", "low"),
        ("deepseek-v4-1-flash-1214", "medium", "medium"),
        ("deepseek-v4-1-flash-1214", "xhigh", "max"),
        ("glm-5.4", "none", "low"),
        ("glm-5.4", "medium", "high"),
        ("glm-5.4", "max", "max"),
        ("MiniMax-M4", "max", "high"),
        ("kimi-k3", "medium", "high"),
        ("qwen4-max", "medium", "medium"),
    ],
)
def test_the_effort_is_one_that_the_model_has(flatkey, caplog, name, asked, sent):
    ask(f"flatkey/{name}", config=GenerateConfig(reasoning_effort=asked))
    ask(f"flatkey/{name}", config=GenerateConfig(reasoning_effort=asked))
    assert [request["reasoning_effort"] for request in flatkey.requests] == [sent, sent]
    warnings = [record.message for record in caplog.records if "effort" in record.message]
    assert len(warnings) == (asked != sent)
    if warnings:
        assert f"'{asked}' is sent as '{sent}'." in warnings[0]


def test_no_effort_is_sent_unasked(flatkey):
    ask("flatkey/glm-5.4")
    assert "reasoning_effort" not in flatkey.requests[0]


def test_the_thinking_goes_back_with_the_result_of_a_tool(flatkey, tmp_path):
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "population", "arguments": json.dumps({"city": "Paris"})},
    }
    flatkey.answers = [
        (200, answer("", reasoning_content="I should look it up.", tool_calls=[call])),
        (200, answer("Paris has 2,100,000 inhabitants.")),
    ]
    log = run(tmp_path, "flatkey/glm-5.4", solver=[use_tools(population()), generate()])
    assert log.samples[0].scores["includes"].value == "C"
    question, thinking, result = flatkey.requests[1]["messages"]
    assert thinking["reasoning_content"] == "I should look it up."
    assert thinking["tool_calls"][0]["id"] == result["tool_call_id"] == "call_1"
    assert result["content"] == "Paris: 2,100,000"
    assert question["role"] == "user"


LATE = {"error": {"message": "overloaded", "type": "new_api_error", "code": "bad_response"}}


def test_a_failure_behind_http_200_is_tried_again(flatkey):
    flatkey.answers = [(200, LATE), (200, answer("Paris"))]
    output = ask("flatkey/glm-5.4")
    assert output.completion == "Paris"
    assert len(flatkey.requests) == 2


def test_a_refused_request_behind_http_200_is_not_tried_again(flatkey):
    error = {"message": "max_tokens is too large", "type": "invalid_request_error", "code": None}
    flatkey.answers = [(200, {"error": error})]
    with pytest.raises(Exception, match="max_tokens is too large"):
        ask("flatkey/glm-5.4")
    assert len(flatkey.requests) == 1


def test_a_content_filter_behind_http_200_is_an_answer(flatkey):
    error = {"message": "The prompt was blocked", "type": "new_api_error", "code": "content_filter"}
    flatkey.answers = [(200, {"error": error})]
    assert ask("flatkey/glm-5.4").stop_reason == "content_filter"
    assert len(flatkey.requests) == 1


def test_an_empty_balance_ends_the_eval(flatkey, tmp_path):
    error = {"message": "Your balance is used up", "code": "insufficient_user_quota"}
    flatkey.answers = [(402, {"error": error})]
    log = run(tmp_path, "flatkey/glm-5.4")
    assert log.status == "error"
    assert "Your balance is used up" in log.error.message
    assert len(flatkey.requests) == 1
