# Inside Qwen · Six-branch study

This experiment tests a four-stage residual intervention in Qwen2.5 1.5B Instruct Q4_K_M on a CPU. Open [Internal_Study.html](Internal_Study.html) in a browser to explore all 720 recorded cases, rotate the prism and simulate a review threshold. The [portable library](../../README.md) runs separately.

**The intervention did not establish an accuracy improvement.** Calibration of the unchanged model gave more useful estimates of correctness on this sample.

| Cohort | Qwen correct | Prism correct | Gains | Losses |
|---|---:|---:|---:|---:|
| Test | 181/360 | 179/360 | 3 | 5 |
| Replication | 176/360 | 173/360 | 0 | 3 |
| Total | 357/720 | 352/720 | 3 | 8 |

Accuracy changed from 49.58% to 48.89%, a difference of −0.69 percentage points (paired 95% interval −1.67 to +0.14, two-sided exact McNemar p = 0.2266). Both groups had negative net changes. The test establishes neither a reliable difference nor equivalence.

The controller chose zero on 410 items and modified 310. Of 15 changed decisions, four switched between two wrong answers. All 72 neutral writes preserved scores. The four unseen subjects gained one correct answer across 240 items. The eight other subjects lost six across 480. Subject-level comparisons are exploratory.

| Alternative | Correct / 720 | Gains vs Qwen | Losses vs Qwen |
|---|---:|---:|---:|
| Four full-strength stages | 350 | 18 | 25 |
| First stage at full strength | 348 | 2 | 11 |
| Four full-strength stages without rotation | 347 | 14 | 24 |

Compared directly with full strength, the controller gained 21 and lost 19 (p = 0.875). At full strength, rotations added three net correct answers over zero angles.

## Calibration and coverage

Qwen’s raw top score averaged 78.92% against 49.58% accuracy. The calibrated estimate averaged 48.40%. Binary Brier error fell from 0.3186 to 0.2155 (paired change −0.1030, 95% interval −0.1263 to −0.0802). A constant scored 0.2500. Error fell in both cohorts, from 0.3004 to 0.2089 and from 0.3367 to 0.2222. Adding first-center consensus to the calibrated Qwen estimate raised error to 0.2184 (change +0.0029, interval +0.0009 to +0.0049).

| Estimated correctness ≥ 70% | Selected | Correct | Wrong | Coverage | Selected accuracy |
|---|---:|---:|---:|---:|---:|
| Qwen, test | 67 | 54 | 13 | 18.61% | 80.60% |
| Qwen, replication | 46 | 41 | 5 | 12.78% | 89.13% |
| Qwen, combined | 113 | 95 | 18 | 15.69% | 84.07% |
| Prism, combined | 114 | 95 | 19 | 15.83% | 83.33% |

For Qwen, the 95% Wilson interval among selected items is 76.2% to 89.7%. The other 607 answers would need review under this policy. The 84.07% figure applies only to selected answers.

## Time and order sensitivity

On 48 warmed pairs, Qwen without callbacks averaged 594.9 ms and the controller averaged 600.0 ms. The unrounded difference was +5.0 ms (+0.85%), with intervals of −14.9 to +24.8 ms and −2.44% to +4.23%. No speedup was established. All 96 runs reproduced the four recorded logits.

A separate permutation of 48 held questions moved the first option to the end. Both models kept the same content on 19 cases and changed on 29. Each got 16 correct before and 19 after, with 9 correct in both orders. This small, exploratory check covers one permutation.

## Use the experiment

Run from this directory. The offline report needs only a browser. Source text is identified by its zero-based row in the [Italian MMMLU CSV](../../docs/REPRODUCE.md). With the verified CSV and local server, you can also load and rerun those questions.

On 64-bit Windows, `START_WINDOWS.cmd` **in this directory** creates a virtual environment and downloads dependencies, model weights (about 986 MB) and the CSV (about 7.6 MB). The launcher in the repository root starts the portable lab instead. Python 3.12 is recommended. Live runs were tested on Linux CPU. Windows launch is unverified. Set `HEX_LARGE` to reuse the exact GGUF in the [input table](../../docs/REPRODUCE.md).

For a manual installation, set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 in a dedicated environment. Building the binding may require CMake and a C++ compiler.

~~~sh
python -m pip install -r requirements.txt
python models.py install
python -c "from protocol42 import original; original()"
python runtime.py
~~~

The interactive comparison shares the prefill. The timing study uses separate requests. For one forward pass per question, send one JSON record per line to `predict42.py`.

~~~powershell
'{"q":"What is seven times eight?","options":["54","56","58","60"]}' | python predict42.py --mode base --threshold 0.70
~~~

`base` uses unchanged Qwen and logistic recalibration. `prism` adds four interventions. `observe` estimates reliability from the first center without altering the answer. The output includes `answer`, `probabilities` in A–D order, `confidence`, `review`, `mode` and `alpha`. Review flags leave the answer intact and trigger no further model call. The fixed internal system prompt and calibration are Italian. The English example is a functional check only.

## Audit and replay

Use Python with NumPy and assertions enabled for `python verify42.py`. Add `--source` to compare against the original CSV. With the model available, run `python test_predict42.py`. Browser tests use Playwright with Chromium and optional `CHROMIUM_PATH`. Run `python test_ui42.py` offline or add `--live`.

~~~sh
python replay42.py local-replay
python replay42.py local-retrain --train
~~~

Choose a fresh output directory for each command. The first uses the supplied adapter parameters. The second rebuilds caches and retrains the adapter. Allow several GB of temporary storage and never import untrusted native caches. Timing, nearly tied choices and retrained parameter digests may vary by hardware and build. The callback depends on private CPU binding internals in llama-cpp-python 0.3.38.

[Methods](METHODS.md) explains the design. See `comparisons.csv` for estimates, `held.jsonl` for traces, `results.json` for aggregates and `timings.json` for pairs. The experimental identifiers and filenames ending in 41 or 42 predate the public release. The original source and parameter digests in `freeze.json` are unchanged. The distribution manifest `SHA256SUMS` covers the English edition. Model weights and the full source dataset are excluded.
