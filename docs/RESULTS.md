# Hexaprism 1.0 · Results

20 December 2026 · Local Linux CPU · [Protocol](METHODS.md) · [Raw observations](../research/runs/) · [Instructions](REPRODUCE.md)

**Use a single pass when response time matters most.** For users already evaluating four cyclic orders, the bounded strategy preserves the winner of the complete probability ensemble for the same scores. It skipped 188 out of 3,840 held calls, with a different benefit on each model. We did not establish a general accuracy improvement.

## Main endpoint

All methods answered the same 320 held questions per model. The first and second halves contained 160 each. The prespecified main comparison was Qwen2.5 1.5B with mean raw logits, with no abstention. Each model saw 60 other questions during calibration only.

| Model | Single, halves | Mean logits, halves | Gains / losses | Difference, percentage points | 95% paired interval | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | 73 + 61 | 69 + 64 | 41 / 42 | −0.31 | −5.63 to +5.00 | 1.0000 |
| Qwen2.5 0.5B | 49 + 42 | 43 + 54 | 43 / 37 | +1.88 | −3.13 to +7.19 | 0.5764 |
| SmolLM2 360M | 39 + 40 | 34 + 48 | 58 / 55 | +0.94 | −5.00 to +7.19 | 0.8509 |

The direction of change reverses between halves on all three models. The two secondary models are close to the 25% chance baseline for four alternatives. Results apply to this Italian subset, prompt and quantization only.

## Probability ensemble and early exit

| Model | Correct, single | Correct, complete probability | Correct, bounded | Different decisions on replay | Calls avoided |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | 134 | 138 | 138 | 0 / 320 | 147 / 1,280 (11.48%) |
| Qwen2.5 0.5B | 91 | 93 | 93 | 0 / 320 | 41 / 1,280 (3.20%) |
| SmolLM2 360M | 79 | 83 | 83 | 0 / 320 | 0 / 1,280 (0%) |

These are replays over the same recorded views. The algorithm consumes a prefix of each trace and does not consult the remaining scores to decide when to stop. Single-pass execution requires 960 calls across the three models. The complete ensemble requires 3,840 and the bounded one 3,652. Gains against a single pass are exploratory and uncertain. On the primary model the probability method recovered 42 errors but introduced 38, a net +4, with a paired interval of −4.06 to +6.56 percentage points and p = 0.738.

The adaptive two-view agreement heuristic used 944 calls on Qwen 1.5B and obtained 132 correct. Stopping merely because two predictions agree has no exact preservation guarantee.

## Direct wall-clock test

Twenty prespecified Qwen 1.5B items were rerun as separate requests, two per subject. Average single-pass latency was 525.6 ms. The full probability strategy used 1,442.3 ms and bounded stopping used 1,317.9 ms. The change against the complete ensemble was −8.62% with a paired bootstrap interval from −11.97% to −4.99%. Eight of 80 scheduled calls were saved. All 20 early-exit choices matched the complete ensemble. The bounded strategy still took about 2.51 times the latency of a single response. A small timing study on one machine cannot predict performance on another server.

## Calibration

Lower binary Brier is better. The constant predictor uses the calibration-set success rate of the same model and policy. This table concerns the single response.

| Model | Raw | Calibrated | Constant |
|---|---:|---:|---:|
| Qwen2.5 1.5B | 0.3566 | 0.2185 | 0.2447 |
| Qwen2.5 0.5B | 0.2948 | 0.2052 | 0.2035 |
| SmolLM2 360M | 0.2054 | 0.1870 | 0.1873 |

Calibrating a score can reduce overconfidence while offering little or no advantage over a constant estimate. This is especially important for the two smallest models. No deployment threshold was established. The 15 profiles reproduce these model- and strategy-specific development fits.

## Document checks

The pilot used 110 synthetic samples. Strict extraction returned five correct values and sent 105 to review. A shortcut that accepted a sole code returned 45 correct values, 10 wrong values and 55 reviews. It is excluded from production paths. On the second set of 80, explicit rules alone returned 40 correct and 40 reviews. The model confirmation step returned no accepted answer on that set. Eight answerable examples had unsupported phrasing.

In the fresh 96-record comparison, the full-document prompt provided 14 correct values and 82 reviews. Focusing on the matching line provided 36 correct and 60 reviews. Eleven incomplete generations were counted as rejected attempts in the focused condition. Both methods used the same deterministic acceptance rule. The rule alone returned all 64 in-contract values, rejected 32 ambiguous or unsupported records and needed no model. This is evidence for removing unnecessary model calls in narrowly specified workflows. It is not evidence that extraction is solved for arbitrary documents.

## Reproducibility limits

The archive contains both successful and unsuccessful conditions. The 960 held model–item pairs are correlated through shared questions. We do not present a significance test treating them as independent. Calibrating or selecting new policies on this held set requires a new untouched sample for confirmation. The native scoring adapter was tested on three ChatML GGUFs. HTTP smoke tests checked actual model requests and rejection handling, not accuracy equivalence between server runtimes. The original Qwen residual intervention and the current portable study used different samples and cannot be ranked by their absolute percentages.
