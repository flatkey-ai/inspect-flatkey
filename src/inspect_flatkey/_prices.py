"""Flatkey's public price list, turned into Inspect's model information.

Inspect knows neither the context window nor the price of `flatkey/<model>`. Both stand in
a public list that needs no key. Once they are registered, logs show what an eval cost,
`--cost-limit` works, and compaction knows how much fits into the model.
"""

from datetime import UTC, datetime
from functools import cache
from importlib.metadata import version
from logging import getLogger
from threading import Lock

import httpx
from inspect_ai.model import ModelCost, ModelInfo, set_model_info
from inspect_ai.model._model_info import _get_custom_model_info
from pydantic import BaseModel, ValidationError

PRICE_LIST_URL = "https://flatkey.ai/api/models/price-index"

logger = getLogger(__name__)


class Rates(BaseModel):
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None


class PeakHours(BaseModel):
    """The hours in which every rate is multiplied."""

    multiplier: float
    utc: list[str]
    days: str

    def include(self, moment: datetime) -> bool:
        if self.days == "monday-friday" and moment.weekday() > 4:
            return False
        clock = moment.strftime("%H:%M")
        return any(start <= clock < end for start, end in (hours.split("-") for hours in self.utc))


class ListedModel(BaseModel):
    """One text model of the list."""

    model: str
    provider: str | None = None
    context_tokens: int | None = None
    starting_price: bool = False
    per_million_tokens: Rates
    peak_hours: PeakHours | None = None

    @property
    def long_prompts_cost_more(self) -> bool:
        return self.starting_price and self.peak_hours is None

    def info(self, moment: datetime) -> ModelInfo:
        """What Inspect should know about the model, with the price at this moment."""
        rates = self.per_million_tokens
        peak = self.peak_hours
        factor = peak.multiplier if peak is not None and peak.include(moment) else 1

        def price(rate: float | None) -> float:
            # without a rate of its own, a cached token costs as much as any other
            return factor * (rates.input if rate is None else rate)

        return ModelInfo(
            organization=self.provider,
            model=self.model,
            context_length=self.context_tokens,
            cost=ModelCost(
                input=price(rates.input),
                output=price(rates.output),
                input_cache_read=price(rates.cache_read),
                input_cache_write=price(rates.cache_write),
            ),
        )


_lock = Lock()
_registered: dict[str, ModelInfo] = {}


def register(model: str, moment: datetime | None = None) -> ListedModel | None:
    """Tell Inspect the context window and the current price of `flatkey/<model>`.

    An entry of the user's own (`set_model_info()`, `--model-cost-config`) stays as it is.
    Returns None for a model that is not in the list.
    """
    listed = price_list().get(model)
    if listed is None:
        return None
    name = f"flatkey/{model}"
    info = listed.info(moment or datetime.now(UTC))
    with _lock:
        current = _get_custom_model_info(name)
        ours = current is None or current is _registered.get(name)
        if ours and current != info:
            set_model_info(name, info)
            _registered[name] = info
    return listed


@cache
def price_list() -> dict[str, ListedModel]:
    """The text models of the list by name. It is read once per process."""
    try:
        response = httpx.get(
            PRICE_LIST_URL,
            headers={"User-Agent": f"inspect-flatkey/{version('inspect-flatkey')}"},
            timeout=10,
            follow_redirects=True,
        )
        response.raise_for_status()
        rows = [row for row in response.json()["data"]["items"] if row["type"] == "text"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
        logger.warning(
            f"Flatkey's price list could not be read ({error!r}). The eval runs without it, "
            "but its log shows no cost, and a cost limit needs --model-cost-config."
        )
        return {}
    listed = {}
    for row in rows:
        try:
            model = ListedModel.model_validate(row)
        except ValidationError:
            continue  # not sold by input and output tokens
        listed[model.model] = model
    return listed
