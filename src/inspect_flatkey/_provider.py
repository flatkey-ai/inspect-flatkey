"""The `flatkey/<model>` provider."""

from functools import cache
from logging import getLogger
from typing import Any

from inspect_ai.model import ChatMessage, GenerateConfig, ModelCall, ModelOutput
from inspect_ai.model._openai import OpenAIResponseError
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI
from inspect_ai.tool import ToolChoice, ToolInfo
from openai import APIError
from typing_extensions import override

from ._efforts import supported_effort
from ._prices import register

logger = getLogger(__name__)


@cache
def _warn_once(message: str) -> None:
    logger.warning(message)


class FlatkeyAPI(OpenAICompatibleAPI):
    """Runs an eval on a model of Flatkey, for example `flatkey/glm-5.4`.

    Reads the key from FLATKEY_API_KEY. All arguments of Inspect's `openai-api` provider work
    here too.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),  # noqa: B008 (Inspect's own signature)
        **model_args: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            config=config,
            service="Flatkey",
            service_base_url="https://router.flatkey.ai/v1",
            **model_args,
        )
        self._listed = register(model_name)
        if self._listed is not None and self._listed.long_prompts_cost_more:
            _warn_once(
                f"{model_name} costs more per token when a prompt is long. The log counts every "
                "call at the basic price. The usage log in the Flatkey console has the exact cost."
            )

    @override
    def canonical_name(self) -> str:
        # Inspect looks models up by this name, and takes one that is spelled alike when it
        # finds none. The full name leads to the entry from Flatkey's list.
        return f"flatkey/{self.model_name}" if self._listed is not None else self.model_name

    @override
    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput | tuple[ModelOutput | Exception, ModelCall]:
        result = await super().generate(input, tools, tool_choice, config)
        if self._listed is not None and self._listed.peak_hours is not None:
            # Flatkey charges the price of the minute in which the answer is finished, and
            # Inspect counts the cost right after this
            register(self.model_name)
        return result

    @override
    def completion_params(self, config: GenerateConfig, tools: bool) -> dict[str, Any]:
        params = super().completion_params(config, tools)
        asked = params.get("reasoning_effort")
        if asked is not None:
            sent, levels = supported_effort(self.model_name, asked)
            if sent != asked:
                _warn_once(
                    f"{self.model_name} has the reasoning efforts {', '.join(levels)}. "
                    f"'{asked}' is sent as '{sent}'."
                )
            params["reasoning_effort"] = sent
        return params

    @override
    def on_response(self, response: dict[str, Any]) -> None:
        """Raise an error that arrived with HTTP 200.

        While a model works on a long answer, Flatkey keeps the connection open with blank
        lines, and the first one sends HTTP 200. A failure after that is reported in the body.
        """
        error = response.get("error")
        if not isinstance(error, dict):
            return
        message = str(error.get("message") or error)
        failure = APIError(message, self.client._client.build_request("POST", "/"), body=error)
        if error.get("type") == "invalid_request_error" or self.handle_stream_error(failure):
            # the request itself is refused, so another try would end the same way
            raise failure
        limited = "rate_limit" in f"{failure.type} {failure.code}"
        raise OpenAIResponseError("rate_limit_exceeded" if limited else "server_error", message)
