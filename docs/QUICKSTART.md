# Run Hexaprism 1.0 locally

Use Python 3.10 or newer. From the extracted project directory, create a virtual environment and install the package.

~~~sh
python -m venv .venv
~~~

On Windows PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux and macOS, use `source .venv/bin/activate`. If you already have an active Anaconda environment with Python 3.10+, you can use it instead.

~~~sh
python -m pip install .
hexaprism --version
hexaprism demo
hexaprism extract --document examples/tickets.txt --anchor UNIT-29
~~~

Expect version `1.0.0`, a simulated choice of Rome in three calls and the active code `BK-4817`. These checks do not require a language model.

## Try your own model

Start a local server with a model you have already installed. Use **one** command matching your setup. Replace the model identifier and port if needed.

~~~sh
hexaprism lab --backend ollama --model qwen2.5:1.5b
hexaprism lab --backend openai --origin http://127.0.0.1:8080 --model my-local-model
~~~

Windows users can also run the root `START_WINDOWS.cmd`. Choose the server and type the name of the loaded model. The lab runs on a temporary loopback port. Stop it with Ctrl+C. The `openai` adapter expects a local compatible server at the bare origin, without a `/v1` suffix.

1. Choose **Multiple choice** and enter four independent options. Avoid references to their positions.
2. Run **One request**. Record the chosen answer and model time.
3. Switch to **Stop once the lead is decisive**. Each vote is mapped back to the original letters. Compare it with **Four orders · mean probability**. A chat server may vary across requests.
4. Use **Service log** to try explicit rules on the included synthetic record. Ambiguous values should go to review.

## Read the result

- `calls` counts requests. Compare saved work with a full ensemble and latency with a single call.
- `support` describes the voting or score evidence. `confidence` stays empty until a matching profile is loaded.
- `review` flags uncertainty or ties. A positive flag never triggers an extra model call.
- The package uses English choice instructions by default. `--language it` switches the system instruction for Italian questions. The included calibration profiles require the Italian prompt and exact input weights. See the [README](../README.md) to fit a new profile.

## Troubleshooting

If a connection fails, verify the local server, model name and port. If you see a profile mismatch, check model, prompt language, strategy and number of options. If the server ignores the one-letter instruction, the adapter rejects the response. A different chat template or a custom scoring callable may be needed. GGUF scoring requires a supported ChatML model with single-token labels.

To explore the recorded experiments without installing anything, open [Hexaprism_1.0_Report.html](../Hexaprism_1.0_Report.html) locally. The [six-branch viewer](../research/internal/Internal_Study.html) is a separate internal Qwen experiment.
