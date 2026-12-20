# Hexaprism 1.0 · Local inference lab

Evaluate how a local language model reacts to the order of its options. Stop a bounded voting ensemble when the remaining calls cannot change the winner. Check structured responses against independent application rules and fit a model-specific estimate of correctness.

[Quick start](docs/QUICKSTART.md) · [Study design](docs/METHODS.md) · [Reproduce the results](docs/REPRODUCE.md) · [Observed results](docs/RESULTS.md)

**Research software.** The portable layer runs outside the model. The six-branch Qwen residual intervention is a separate, optional [historical study](research/internal/README.md). No weights are patched by the portable package. We make no claim of universal improvement, factual verification of free text, or acceleration over a single model call.

## Results in brief

On 320 held Italian multiple-choice items per model, the early probability rule produced the same decisions as the full probability ensemble on all 960 recorded comparisons. Counting retained model calls across the three models, it used 3,652 of 3,840. A single pass only requires 960. The prespecified raw-logit comparison did not show an accuracy improvement.

| Model | Single correct | Mean logits correct | Full and early probability correct | Calls avoided vs full probability |
|---|---:|---:|---:|---:|
| Qwen2.5 1.5B | 134 | 133 | 138 | 147 of 1,280 |
| Qwen2.5 0.5B | 91 | 97 | 93 | 41 of 1,280 |
| SmolLM2 360M | 79 | 82 | 83 | 0 of 1,280 |

The useful guarantee concerns the selected label for identical observed scores. Agreement does not imply correctness. See the [interactive offline report](Hexaprism_1.0_Report.html) for the distinction between estimated call savings and measured latency.

## Install from a downloaded archive or a Git checkout

Use Python 3.10 or later. Run from the repository root in a virtual environment. The core library needs no additional runtime dependencies.

```bash
python -m pip install .
hexaprism demo
hexaprism extract --document examples/tickets.txt --anchor UNIT-29
```

The demo uses a **simulated voter** and the extraction example uses **explicit rules**. Neither command needs a model. The following commands run actual model requests. First start your preferred local server and select a model that is already installed. Replace the sample name with the model identifier your server exposes.

```bash
hexaprism lab --backend ollama --model qwen2.5:1.5b
hexaprism lab --backend openai --origin http://127.0.0.1:8080 --model my-local-model
```

The lab opens a browser on the same machine. Stop the Python process with Ctrl+C. On Windows you can also run `START_WINDOWS.cmd` from the extracted source tree. No model download or dependency installation is triggered by that launcher.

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

- Experimentally exercised with Qwen2.5 Instruct 1.5B and 0.5B plus SmolLM2 360M on Linux CPU. Direct GGUF scoring and server chat are different interfaces.
- Real local smoke tests with Ollama and llama-cpp-python's OpenAI-compatible server both returned the expected choice. The OpenAI-compatible copy-only extraction example went to review after two attempts. See [server logs](research/runs/) for the small smoke-test summaries.
- HTTP is limited to loopback origins with explicit ports. The client does not follow redirects or set up remote inference. Local servers can have their own remote routing and logging. Choose a locally hosted model and review server configuration before entering private data. No automatic fallback service is built in.
- Responses may be slow. The lab serializes requests on one context. Chat servers must respect system prompts and return a parseable choice. No GPU, Windows, macOS or multi-user throughput claim is made. Do not connect this research example directly to control systems.

## Development

```bash
python -m unittest discover -s tests -v
python -m pip install ".[research]"
python research/verify.py
```

The CI workflow runs package tests on Linux and Windows and checks observations without downloading a base model. The static report is `Hexaprism_1.0_Report.html`. Open the downloaded file locally. [Contribution guide](CONTRIBUTING.md) · [Security notes](SECURITY.md)

## License

MIT for the project code. Upstream models, binding binaries and benchmark inputs remain subject to their own terms. See [NOTICE.md](NOTICE.md).
