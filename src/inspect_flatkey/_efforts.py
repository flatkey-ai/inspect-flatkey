"""Which reasoning efforts the models take."""

SCALE = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Every level was sent to the model through Flatkey in December 2026. The levels that are
# missing here were refused with HTTP 400. Other models get the level as it was asked for.
EFFORTS = {
    "MiniMax-M4": ("low", "high"),
    "deepseek-v4-1-flash-1214": ("none", "low", "medium", "high", "max"),
    "gemini-4-hydrogen": ("low", "high"),
    "glm-5.4": ("low", "high", "max"),
    "kimi-k3": ("none", "low", "high", "max"),
}


def supported_effort(model: str, asked: str) -> tuple[str, tuple[str, ...]]:
    """The level to send and the levels that the model has.

    A level that the model lacks becomes the next higher one, or the highest it has.
    """
    levels = EFFORTS.get(model, ())
    if not levels or asked in levels or asked not in SCALE:
        return asked, levels
    higher = [level for level in levels if SCALE.index(level) > SCALE.index(asked)]
    return (higher or levels[-1:])[0], levels
