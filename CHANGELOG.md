# Hexaprism 1.0

First public release · v1.0.0

- Run a local lab, CLI or Python callback with Ollama, a loopback OpenAI-compatible server or supported ChatML GGUF models.
- Compare a single answer with cyclic option orders, aggregate aligned scores and stop when remaining votes cannot change the probability or vote winner.
- Fit a correctness estimator on separate labelled data. Profile matching includes model identity, prompt language, strategy and option count.
- Validate structured output against explicit rules and send ambiguous records to review.
- Explore two offline reports, including the six-branch Qwen intervention and a separate portable study of 960 held model–question pairs.
- Reproduce the analyses with stored observations, integrity checks and test scripts.

English is the default language for the interface, examples and portable choice instructions. The original measurements used Italian MMMLU questions. The early rule preserved the full probability decision on the 960 recorded comparisons, saving 188 of 3,840 calls. Neither primary study established an accuracy improvement. A single call remains the speed baseline.

Start with [the guide](docs/QUICKSTART.md), then review [results and limitations](docs/RESULTS.md).
