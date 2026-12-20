# Reproduce the experiments

Run the following from the root of an extracted copy or clone. Use Python 3.12 and keep the original observation files unchanged. All new output paths below go under the ignored `local/` directory. The portable core uses only the standard library. The analysis adds NumPy. Full live reproduction also needs llama-cpp-python, the models and the Italian MMMLU CSV.

## Verify the archived results without a model

```bash
python -m pip install ".[research]"
python -m unittest discover -s tests -v
python research/verify.py
```

The audit checks recorded file hashes, the frozen collection code, cohort sizes, 960 held model–item pairs, agreement of early and full decisions, the calibration scores, synthetic response traces, the timing triples and the original internal study. Do not use Python's optimized mode for these checks. To verify the earlier study against source labels, follow its [original instructions](../research/internal/README.md).

## Obtain the inputs

The code, weights and dataset have different licenses. Review upstream terms for the inputs you choose. This repository does not bundle base model files or the source benchmark text. Download these exact inputs for replication. Save them under the listed relative paths.

| Path | Source | SHA-256 |
|---|---|---|
| local/it.csv | [Italian MMMLU CSV](https://huggingface.co/datasets/openai/MMMLU/resolve/325a01dc3e173cac1578df94120499aaca2e2504/test/mmlu_IT-IT.csv) | `42c59e0902f0915b0e172aaa7d2e8f3bbf91f469983e900bba7441082d859996` |
| local/q15.gguf | [Qwen2.5 1.5B Instruct Q4_K_M](https://registry.ollama.ai/v2/library/qwen2.5/blobs/sha256:183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4) | `183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4` |
| local/q05.gguf | [Qwen2.5 0.5B Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf) | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| local/smol.gguf | [SmolLM2 360M Instruct Q8_0](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f/smollm2-360m-instruct-q8_0.gguf) | `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201` |

For scripted downloads, run `python research/fetch.py local`. This is optional and downloads approximately 1.87 GB in total. Existing files are checked and mismatches fail without overwriting them. Downloads can become unavailable if a host changes a URL.

## Collect new scores

Use six inference threads with BLAS threading disabled. To match the original run set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before starting. The tested versions are Python 3.12.16, NumPy 2.3.5 and llama-cpp-python 0.3.38 on Linux CPU. The direct GGUF backend uses a private logits accessor in the pinned binding. Installation from source may need CMake and a C++ compiler. The CLI HTTP modes do not require these packages.

```bash
python -m pip install ".[gguf,research]"
python research/sample.py local/it.csv
python research/collect.py q15 local/q15.gguf local/it.csv local/replay
python research/collect.py q05 local/q05.gguf local/it.csv local/replay
python research/collect.py smol local/smol.gguf local/it.csv local/replay
python research/analyze.py local/replay
python research/profiles.py local/it.csv local/replay local/profiles
python research/timing.py local/q15.gguf local/it.csv local/replay/timing.jsonl
```

The collector resumes a completed prefix in a matching output folder. Do not concatenate runs from different machines. Record any interruptions and inspect the last JSONL line before resuming. After the first three models, inspect `local/replay/summary.json` and `predictions.csv`. Letter indices are zero-based in these files. The numerical results can change with hardware, model files or the inference library. The library profile check is deliberately conservative. Recalibrate on your own distribution when using different data or templates.

## Chat servers and synthetic records

We tested a real Ollama 0.40.25 loopback server and the local OpenAI-compatible server of llama-cpp-python 0.3.38. Both loaded the same Qwen2.5 0.5B GGUF. Use the actual model name and port on your machine. The Ollama import used a Modelfile with FROM pointing at the Qwen 0.5B file and three parameters, num_ctx 1024, num_thread 2 and temperature 0. Only import files from sources you trust. No API credentials are required by the example servers.

```bash
python research/smoke.py ollama http://127.0.0.1:11434 hexaprism-q05
python research/smoke.py openai http://127.0.0.1:8080 hexaprism-q05
python research/fields.py hexaprism-q05 http://127.0.0.1:11434 local/replay/fields.jsonl
python research/status_test.py hexaprism-q05 http://127.0.0.1:11434 local/replay/status.jsonl
python research/focused.py hexaprism-q05 http://127.0.0.1:11434 local/replay/focused.jsonl
python research/audit_extra.py local/replay
```

Only the smoke tests require both server interfaces. The synthetic study uses Ollama. Two early attempts at the focused follow-up stopped on an incomplete generation before a complete run was available. After implementing bounded retry for truncated completions we reran the entire 96-item sample. The archived run counts such attempts. Timings from the live extraction calls overlap some collection activity. Do not use them to infer hardware throughput.

Optional browser check with Playwright for Python and Chromium installed separately. Set CHROMIUM_PATH to an installed executable if needed.

```bash
python research/check_browser.py
python research/check_browser.py hexaprism-q05 ollama http://127.0.0.1:11434
```

The first invocation uses a deterministic fixture. The second runs a live request. The browser check tests the interface, not the model's general performance.

## Archive provenance

Version 1.0 is the public package. Identifiers such as 4.2 in the immutable plans and research filenames refer to the earlier laboratory protocol. The frozen collector, scorer and choice functions in `research/frozen/` preserve the original run. The audit checks their hashes against `research/runs/lock.json` and replays the saved scores with the current package. The public package uses `math.fsum` for the softmax denominator to preserve ties across option permutations on Python 3.10.

Use the live scripts for new collections. They request the original Italian prompt explicitly. The current CLI uses English by default. The profile IDs were migrated for the public release without changing the model digests, coefficient values or training keys.

The internal study keeps the original measured values, experimental source files covered by its freeze, paper trail and Italian benchmark inputs. A few diagnostic strings in that preserved source use the original language. English names in the derived comparison table and refreshed distribution hashes belong to the public edition. The package does not include base models, external credentials or the full MMMLU text.
