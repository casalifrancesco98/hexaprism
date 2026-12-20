<h1 align="center">
  <img src="docs/images/hexaprism.jpg" width="100%" alt="Hexaprism 1.0 — Local LLM evaluation">
</h1>

<p align="center">
  <a href="#try-it-without-a-model"><strong>Try the demo</strong></a> ·
  <a href="#test-your-own-model">Open the lab</a> ·
  <a href="#benchmark-results">Results</a> ·
  <a href="docs/REPRODUCE.md">Reproduce the study</a> ·
  <a href="https://github.com/casalifrancesco98/hexaprism/releases/tag/v1.0.0">Download v1.0</a>
</p>

**Would your local LLM pick the same answer if you moved the first option to the end?**

Qwen2.5 1.5B picked a different answer on **152 of 320** [Italian questions](docs/METHODS.md) after that single change. We tracked which option it picked as the letters moved. [Check the count](#check-the-count).

Hexaprism is a Python toolkit for testing that behavior on your own machine. It rotates multiple-choice options, maps each vote back to the original answer and can stop once the remaining votes cannot change the winner. It works with **Ollama**, **local OpenAI-compatible servers** and **supported GGUF models** without changing model weights.

## Try it without a model

Use Python 3.10+ in a virtual environment. The core package uses only the Python standard library.

```bash
python -m pip install https://github.com/casalifrancesco98/hexaprism/releases/download/v1.0.0/hexaprism_local-1.0.0-py3-none-any.whl
hexaprism demo
```

```json
{"simulation": true, "answer": "Rome", "used": 3, "saved": 1}
```

The simulated voter picks Rome three times. With one vote left, no other city can catch up. Hexaprism skips the fourth call.

## Test your own model

Start your local server, then run **one** command below. Replace the model name with one you already have installed.

```bash
# Ollama
hexaprism lab --backend ollama --model qwen2.5:1.5b

# Local OpenAI-compatible server
hexaprism lab --backend openai --origin http://127.0.0.1:8080 --model my-local-model
```

The lab opens in your browser. Try **One request** first, then **Stop once the lead is decisive**. Compare the selected answer, votes and request count. Press Ctrl+C in the terminal to stop the lab.

![Hexaprism lab with four cities and a simulated result. Three votes map back to B, Rome, so the fourth request is skipped.](docs/images/lab.png)

*The screenshot uses the [simulated voter](research/check_browser.py). The three Bs refer to Rome's original position, even as the letter shown to the voter changes.*

On Windows you can also run `START_WINDOWS.cmd` from the [extracted project](https://github.com/casalifrancesco98/hexaprism/releases/download/v1.0.0/hexaprism-1.0.0.zip). The launcher does not install dependencies or download models. See the [setup guide](docs/QUICKSTART.md) for troubleshooting.

## Benchmark results

We tested three models on the same 320 held-out Italian MMMLU questions. We then replayed the recorded scores to see when we could stop early and still get the same answer as the full four-order ensemble.

![The bounded strategy skipped 147 of 1,280 calls on Qwen2.5 1.5B, 41 on Qwen2.5 0.5B and none on SmolLM2 360M. All 960 decisions matched the full probability ensemble on replay.](docs/images/early-stopping.png)

**188 of 3,840 calls could be skipped** on these traces. The bounded strategy used 3,652 calls. A single pass needed just 960 and was fastest in the [separate timing test](docs/RESULTS.md#direct-wall-clock-test). The prespecified comparison of mean raw logits with a single pass did not establish an accuracy gain.

<details>
<summary><strong>Correct answers by model and strategy</strong> · 320 questions per model</summary>

| Model | Single pass | Mean logits | Full probability | Bounded probability |
|---|---:|---:|---:|---:|
| Qwen2.5 1.5B | 134 | 133 | 138 | 138 |
| Qwen2.5 0.5B | 91 | 97 | 93 | 93 |
| SmolLM2 360M | 79 | 82 | 83 | 83 |

The stopping rule preserves the winning label for the same observed scores. Both strategies can select a wrong answer. Fresh requests to a chat server may produce different scores or votes.

</details>

### Check the count

To reproduce the opening observation, run this Python snippet from the [extracted project](https://github.com/casalifrancesco98/hexaprism/releases/download/v1.0.0/hexaprism-1.0.0.zip) root. The [saved choices](research/runs/q15.jsonl) already use the original option indices. This comparison checks the first rotation only and excludes calibration items.

```python
import json
from pathlib import Path

lines = Path("research/runs/q15.jsonl").read_text(encoding="utf-8").splitlines()
rows = [r for r in map(json.loads, lines) if r["part"] in ("test", "replication")]
changed = sum(r["views"][0]["choice"] != r["views"][1]["choice"] for r in rows)
print(changed, "of", len(rows))  # 152 of 320
```

[Methods](docs/METHODS.md) · [Results and limitations](docs/RESULTS.md) · [Raw predictions](research/runs/predictions.csv) · [Offline report](Hexaprism_1.0_Report.html)

## Work with the examples

For example datasets, calibration profiles and the interactive offline report, [download and extract the source archive](https://github.com/casalifrancesco98/hexaprism/releases/download/v1.0.0/hexaprism-1.0.0.zip) or clone this repository. From the project root, install the local package and try a service log.

```bash
python -m pip install .
hexaprism extract --document examples/tickets.txt --anchor UNIT-29
```

The rule finds the current code `BK-4817` on line 2 without a model call. You can also try **Service log** in the lab.

### Ask, measure, calibrate

```bash
hexaprism ask --backend ollama --model qwen2.5:1.5b --strategy bounded --question "What is the capital of Italy?" --options Turin Rome Naples Bologna
hexaprism evaluate --model qwen2.5:1.5b --strategy balanced --data examples/test.jsonl
hexaprism calibrate --model qwen2.5:1.5b --strategy balanced --data examples/quiz.jsonl --out profile-local.json
hexaprism evaluate --model qwen2.5:1.5b --strategy balanced --data examples/test.jsonl --profile profile-local.json
```

The example files are deliberately tiny installation checks. Use representative, separately labelled datasets before using a profile for decisions. Each UTF-8 JSONL line must contain a question, two to eight distinct alternatives and one gold letter. Evaluation rejects identical normalized questions from training. The callback never receives the gold label.

```json
{"question":"Which ocean is largest?","options":["Atlantic","Pacific","Indian","Arctic"],"gold":"B"}
```

| Strategy | Behaviour |
|---|---|
| single | Original order, one model request |
| adaptive | Two orders, stop if both choose the same content. This can change the final winner |
| balanced | All cyclic orders, mean of aligned logits or label votes |
| probability | All cyclic orders, mean of normalized probabilities or label votes |
| bounded | Skip remaining orders only if they cannot change the probability or vote winner |

Use self-contained alternatives. Avoid relative choices such as “all of the above” or “A and C”. Option reordering can change the meaning of such questions. A tie is flagged. Uncalibrated support, vote agreement and a certified lower bound on the margin are different quantities from probability of correctness. Without a fitted profile, `confidence` is null. A positive `review` flag recommends checking the answer and never makes another call on its own.

### Direct GGUF scoring

```bash
python -m pip install ".[gguf]"
hexaprism lab --backend gguf --model local/q15.gguf --language it --profile profiles/q15-bounded.json
```

English is the default choice prompt. Use `--language it` with the bundled profiles and Italian questions. For English, omit both `--language it` and `--profile` or fit a fresh English profile. Calibration is bound to the prompt language. The reported accuracy measurements apply to the original Italian benchmark.

This optional path expects the pinned CPU binding, ChatML framing and single-token A–H letters for the options in use. The shipped profiles require exactly four options, Italian prompts, the indicated weights and matching strategy. Change or remove the profile when changing the strategy. They are small-sample research estimates. Most chat servers expose only generated text. In that case Hexaprism counts votes and does not infer unavailable logits.

### Integrate a different model

```python
from hexaprism import bounded, checked, strict_object

def run_choice(my_scorer, question, options):
    # my_scorer(question, reordered_options) returns logits OR one letter
    result = bounded(my_scorer, question, options)
    return result.answer, result.used, result.saved

def run_structured(my_chat, task):
    # my_chat(system_prompt, user_prompt) returns a string
    return checked(my_chat, "Reply in JSON", task, strict_object, max_attempts=2)
```

Use a callable to integrate a third-party runtime. Return finite raw logits in the **presented order**, or a single letter. Do not pass normalized probabilities as logits. For open-ended tasks provide an independent validation function which returns the validated value or raises `hexaprism.Reject`. The built-in JSON check only validates format. It cannot certify factual accuracy. The service-log example supports a narrow grammar. Its default `rules` mode avoids inference. `confirmed` also asks the model and accepts only when the rule and answer agree. `copy` only checks presence on the matched line, so it may select a historical value.

## Compatibility and operational limits

Hexaprism is research software. The portable package runs outside the model. The six-branch Qwen residual intervention is a separate, optional [historical study](research/internal/README.md).

- Experimentally exercised with Qwen2.5 Instruct 1.5B and 0.5B plus SmolLM2 360M on Linux CPU. Direct GGUF scoring and server chat are different interfaces.
- Real local smoke tests with Ollama and llama-cpp-python's OpenAI-compatible server both returned the expected choice. The OpenAI-compatible copy-only extraction example went to review after two attempts. See [server logs](research/runs/) for the small smoke-test summaries.
- HTTP is limited to loopback origins with explicit ports. The client does not follow redirects or set up remote inference. Local servers can have their own remote routing and logging. Choose a locally hosted model and review server configuration before entering private data. No automatic fallback service is built in.
- Responses may be slow. The lab serializes requests on one context. Chat servers must respect system prompts and return a parseable choice. No GPU, Windows, macOS or multi-user throughput claim is made. Do not connect this research example directly to control systems.

## Share a result

Tried a different model? [Report what you observed](https://github.com/casalifrancesco98/hexaprism/issues/new) with a synthetic question, model and quantization, backend, and the original and rotated choices. Include failures and unchanged answers too. Keep private prompts, keys and local paths out of public issues. See the [contribution guide](CONTRIBUTING.md).

## Development

```bash
python -m unittest discover -s tests -v
python -m pip install ".[research]"
python research/verify.py
```

The CI workflow runs package tests on Linux and Windows and checks observations without downloading a base model. The static report is `Hexaprism_1.0_Report.html`. Open the downloaded file locally. [Contribution guide](CONTRIBUTING.md) · [Security notes](SECURITY.md)

## License

MIT for the project code. Upstream models, binding binaries and benchmark inputs remain subject to their own terms. See [NOTICE.md](NOTICE.md).
