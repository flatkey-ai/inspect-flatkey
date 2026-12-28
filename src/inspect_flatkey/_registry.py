"""What Inspect loads through the entry point in pyproject.toml."""

from inspect_ai.model import ModelAPI, modelapi


@modelapi(name="flatkey")
def flatkey() -> type[ModelAPI]:
    from ._provider import FlatkeyAPI

    return FlatkeyAPI
