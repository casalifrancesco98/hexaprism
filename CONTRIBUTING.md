# Contributing

Try a new backend with a non-sensitive local input first. Share a small, synthetic reproduction, operating system, Python version, backend version, model identifier and quantization. Leave out personal paths, prompts, keys, model weights and local profiles.

Before opening a change, run `python -m unittest discover -s tests -v`. For changes to the research code also run `python research/verify.py` with the research extra installed. Keep the published observations unchanged. Put new measurements in a separate directory with a recorded sampling plan and an explicit comparator.

Report both positive and negative outcomes. Specify the number of unique questions, the number of calls, failures, unsupported inputs, ties, accepted wrong answers, review rate, warm-up, hardware and uncertainty. Compare compute against both one call and the complete ensemble. Reusing the published held items for tuning makes them development data.

The original research snapshot is under research/internal. The portable library is under src/hexaprism. The historical adapter requires a specific model hash. A portable change should not require importing this adapter.
