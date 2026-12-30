# inspect-flatkey

[Inspect](https://inspect.aisi.org.uk/) is the evaluation framework of the UK AI Security Institute. This package adds Flatkey's chat models to it, paid by use.

[Flatkey](https://flatkey.ai/?utm_source=inspect&utm_medium=plugin&utm_campaign=own_inspect) is an AI infrastructure platform with one API key for AI models and tools: images (Nano Banana 3, GPT Image 2.6), video (Seedance 2.5, Kling 4.0, Wan 3.0) and text (Gemini, DeepSeek, Qwen, Kimi, GLM).

- **The cost of every eval.** Inspect ships without prices. This package reads Flatkey's public price list, so the log shows an estimated cost for each sample, and `--cost-limit` applies to that estimate.
- **Context windows.** They come from the same list, so Inspect's compaction knows how much fits into a model.
- **Thinking.** `--reasoning-effort` is sent as a level that the model has. Thinking text goes back to the model together with the results of its tools.

Flatkey makes this package and sells the API it connects to.

## Install

```bash
pip install git+https://github.com/flatkey-ai/inspect-flatkey
```

You need Python 3.11 and Inspect 0.3.298, or newer versions. [Create an API key](https://console.flatkey.ai/sign-up?redirect=/keys&utm_source=inspect&utm_medium=plugin&utm_campaign=own_inspect), add balance, and set the key:

```bash
export FLATKEY_API_KEY=your-key
```

## Use

```bash
inspect eval my_eval.py --model flatkey/deepseek-v4-1-flash-1214
```

Several models in one go. A sample ends once it has cost more than 20 cents:

```bash
inspect eval my_eval.py --model flatkey/glm-5.4,flatkey/kimi-k3.1-pro,flatkey/qwen4-max --cost-limit 0.20
```

A second model as the grader:

```bash
inspect eval my_eval.py --model flatkey/deepseek-v4-1-flash-1214 --model-role grader=flatkey/glm-5.4
```

In Python:

```python
from inspect_ai.model import get_model

model = get_model("flatkey/glm-5.4")
```

[flatkey.ai/models](https://flatkey.ai/models?utm_source=inspect&utm_medium=plugin&utm_campaign=own_inspect) has the names and prices of all models.

## Cost

Inspect's log viewer shows the cost in the **Models** tab. In the log it is `total_cost`, for the whole eval and for each sample. It is worked out from the price list. What you really pay stands in the [usage log](https://console.flatkey.ai/usage-logs) of the Flatkey console, and it can differ in two cases:

- **DeepSeek's peak hours.** DeepSeek models cost twice as much from Monday to Friday, 01:00 to 04:00 and 06:00 to 10:00 UTC, and every call is counted at the price of its hour. There is no surcharge on Chinese public holidays. This package doesn't know them and shows too much on those days.
- **Long prompts.** Some Grok, Qwen and Gemini models cost more per token when a prompt is long. The log counts the basic price, and you see a warning.

The list is read once, when a model is first used, from `https://flatkey.ai/api/models/price-index` and without your key. If it can't be reached, the eval runs and shows no cost.

Your own numbers win over the list: use [`set_model_info()`](https://inspect.aisi.org.uk/reference/inspect_ai.model.html#set_model_info) or `--model-cost-config`.

## Thinking

| Model | Levels of `--reasoning-effort` |
| --- | --- |
| `deepseek-v4-1-flash-1214` | none, low, medium, high, max |
| `glm-5.4` | low, high, max |
| `kimi-k3` | none, low, high, max |
| `MiniMax-M4` | low, high |
| `gemini-4-hydrogen` | low, high |

A level that a model lacks is sent as the next higher one, or as its highest, and you see a warning. For example, `medium` becomes `high` for `glm-5.4`. Other models get the level as you set it.

DeepSeek's own API refuses a tool that is forced with `tool_choice` while the model thinks. If an eval forces a tool, use `--reasoning-effort none`.

## Options

The arguments of Inspect's [OpenAI-compatible provider](https://inspect.aisi.org.uk/providers.html#openai-api) work here too, for example `-M stream=true` or `-M emulate_tools=true`. `FLATKEY_BASE_URL` replaces the address `https://router.flatkey.ai/v1`.

Inspect repeats a call that failed on the way, and by default as often as it takes. `--max-retries` sets a limit.

## What was tested

The tests run Inspect 0.3.298 with this package against a stand-in for Flatkey on the same computer. They cover the cost at normal and peak hours, a cost limit, tool calls with thinking text, effort levels and errors. The levels in the table above were tried on Flatkey itself. Nobody has run a whole eval on a real model with this version yet. If something goes wrong, please [open an issue](https://github.com/flatkey-ai/inspect-flatkey/issues).

Your prompts go to Flatkey and from there to the model: [privacy policy](https://flatkey.ai/privacy).

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

[MIT](LICENSE)
