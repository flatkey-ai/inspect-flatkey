from datetime import datetime

import pytest
from conftest import DEEPSEEK, NORMAL_HOUR, PEAK_HOUR
from inspect_ai.model import ModelCost, ModelInfo, get_model_info, set_model_cost, set_model_info

from inspect_flatkey._prices import ListedModel, price_list, register

NAME = "flatkey/deepseek-v4-1-flash-1214"


def test_reads_the_text_models_once(flatkey):
    assert list(price_list()) == ["deepseek-v4-1-flash-1214", "glm-5.4", "qwen3.7-plus"]
    price_list()
    assert flatkey.price_list_reads == ["inspect-flatkey/0.1.0"]


def test_registers_context_window_and_price(flatkey):
    register("qwen3.7-plus")
    info = get_model_info("flatkey/qwen3.7-plus")
    assert (info.organization, info.model, info.input_tokens) == ("Qwen", "qwen3.7-plus", 256000)
    assert info.cost == ModelCost(
        input=0.32, output=1.28, input_cache_read=0.032, input_cache_write=0.4
    )


def test_a_cached_token_without_its_own_price_costs_as_much_as_any_other(flatkey):
    register("glm-5.4")
    assert get_model_info("flatkey/glm-5.4").cost.input_cache_write == 1.12


@pytest.mark.parametrize(
    ("moment", "factor"),
    [
        (NORMAL_HOUR, 1),
        (PEAK_HOUR, 2),
        ("2026-12-28T00:59:59+00:00", 1),
        ("2026-12-28T01:00:00+00:00", 2),
        ("2026-12-28T03:59:59+00:00", 2),
        ("2026-12-28T04:00:00+00:00", 1),
        ("2027-01-01T09:59:00+00:00", 2),  # a Friday
        ("2027-01-02T09:59:00+00:00", 1),  # a Saturday
    ],
)
def test_the_price_follows_the_hour(moment, factor):
    cost = ListedModel.model_validate(DEEPSEEK).info(datetime.fromisoformat(moment)).cost
    assert cost.model_dump() == pytest.approx(
        {
            "input": 0.12 * factor,
            "output": 0.48 * factor,
            "input_cache_read": 0.0024 * factor,
            "input_cache_write": 0.12 * factor,
        }
    )


def test_the_next_hour_replaces_the_price(flatkey):
    register("deepseek-v4-1-flash-1214", datetime.fromisoformat(NORMAL_HOUR))
    assert get_model_info(NAME).cost.output == 0.48
    register("deepseek-v4-1-flash-1214", datetime.fromisoformat(PEAK_HOUR))
    assert get_model_info(NAME).cost.output == 0.96


def test_an_entry_of_the_user_stays(flatkey):
    set_model_info(NAME, ModelInfo(context_length=5000))
    register("deepseek-v4-1-flash-1214")
    assert get_model_info(NAME).context_length == 5000


def test_a_price_of_the_user_stays(flatkey):
    register("deepseek-v4-1-flash-1214", datetime.fromisoformat(NORMAL_HOUR))
    mine = ModelCost(input=1, output=2, input_cache_write=1, input_cache_read=1)
    set_model_cost(NAME, mine)
    register("deepseek-v4-1-flash-1214", datetime.fromisoformat(PEAK_HOUR))
    assert get_model_info(NAME).cost == mine
    assert get_model_info(NAME).context_length == 1000000


@pytest.mark.parametrize(
    ("status", "reply"), [(503, {"error": "down"}), (200, {"items": []}), (200, "maintenance")]
)
def test_without_the_list_there_is_one_warning_and_no_price(flatkey, caplog, status, reply):
    flatkey.price_list_status, flatkey.price_list = status, reply
    assert register("glm-5.4") is None
    assert register("qwen3.7-plus") is None
    assert len(flatkey.price_list_reads) == 1
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "price list could not be read" in caplog.text
