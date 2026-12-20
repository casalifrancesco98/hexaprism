# Methods and audit trail

**Study date** 20 December 2026

**Scope** Offline multiple choice on Italian text and a separate controlled extraction example. This is a research release with frozen observations. No claim of general language-model improvement, universal compatibility, or new mathematical theory is made.

## What was carried forward

The historical implementation in [research/internal](../research/internal/) modifies the residual stream of one specific frozen Qwen model. In that earlier 720-question test the adaptive intervention scored 352 correct against 357 for the original model. It did not meet its success criterion. In 29 of 48 follow-up items, moving the first option to the end changed the content selected by each system. Those observations motivated a portable study of sensitivity to answer position.

The portable implementation exposes cyclic task views, maps each selection back to its original content, and combines the aligned evidence at one decision point. Four options give four cyclic views. They do not give six latent branches. These are separate experiments. The optional historical code, weights, lock files and Italian method notes are kept outside the installable library. Never load internal state snapshots from third parties.

## Data

The portable test uses [MMMLU IT-IT](https://huggingface.co/datasets/openai/MMMLU/tree/325a01dc3e173cac1578df94120499aaca2e2504/test), CSV SHA-256 `42c59e0902f0915b0e172aaa7d2e8f3bbf91f469983e900bba7441082d859996`. The first data row after the header is 0. No prompts or answer option text from this corpus are included in the exported observations.

We removed all 2,040 earlier questions by case-folded question text with normalized whitespace. The sampling script skips missing and duplicate alternatives, items with 265 or more combined characters, and some references to other answer positions. This last filter is heuristic. It can miss dependencies. Existing pretraining contamination and paraphrases cannot be ruled out. The 10 subjects cover elementary and high school mathematics, conceptual physics, prehistory, philosophy, microeconomics, macroeconomics, global facts, formal logic and machine learning. Each contributed six calibration, sixteen test and sixteen replication items. Selection was seeded with 424216. The two held halves come from the same corpus. Replication here tests consistency within that distribution.

The same 320 held questions were used for each model. Thus 960 model–item pairs are **320 unique held questions**, not 960 independent questions. The 60 calibration items are disjoint from both held halves. We keep all held items. All alternatives are forced choices. There is no open-ended QA benchmark.

## Registered comparison

[plan.json](../research/plan.json), [split.json](../research/split.json) and [lock.json](../research/runs/lock.json) identify the local plan, assignment and original collection code. The collection script checks these hashes at each model start. These are internal records and do not provide a third-party timestamp.

The prespecified primary endpoint is paired accuracy of the arithmetic mean of aligned **raw logits** over all cyclic shifts versus the unshifted score on Qwen2.5 1.5B Instruct. An improvement requires a positive difference in both 160-item halves and a two-sided exact McNemar p-value below 0.05 on the pooled 320. The exact test conditions on the number of discordant correct/incorrect pairs. Differences between wrong choices count as changes but give neither a gain nor a loss. Percentile intervals resample paired item differences 10,000 times within subject and half. All other comparisons, including bounded stopping, timings, extraction, calibration and the other models, are exploratory. We applied no multiple-testing correction to those diagnostics. Lack of statistical significance does not establish equivalence.

The file [supplement.json](../research/supplement.json) describes additional comparisons defined during collection. The packaged scripts preserve negative results. Neither the scope of the dataset nor the choice of primary comparison should be changed in response to its outcome.

## Inference and aggregation

The original study asks in Italian for the letter of the correct option, then give one question and four options. ChatML strings are constructed directly. The first call uses the original ordering. A left shift of k moves position j to original content (j+k) modulo n. Scores and votes are aligned by this mapping **before** being aggregated. GGUF inference uses the logits of the single-token labels A through D. It is not greedy free-text generation. Chat servers are asked for a label and can fail the format check. A response containing a label followed by the exact matching option is allowed. An unparseable response raises an error and does not become an artificial vote.

| Method | Value combined | Calls with 4 options |
|---|---|---:|
| single | Original answer scores | 1 |
| balanced | Mean of aligned logits | 4 |
| adaptive | As above, stop if the first two winners agree | 2 or 4 |
| probability | Mean of per-view softmax probabilities | 4 |
| bounded | Same probability objective, stop on a strict bound | 3 or 4 |
| vote, vote_fast | One-hot argmax labels in the analysis | 4 or 3–4 |

For a text callback all values are one-hot votes and bounded stopping concerns the plurality result. The vote columns reconstructed from GGUF logits are **proxies**, not measurements of Ollama chat accuracy. Chat and raw scoring can differ. The ensemble tie break chooses the lexicographically first option text in an exact score tie and flags the tie. A single view uses its first maximizing label. This tie convention can affect outcomes. Cyclic averaging covers n orders rather than n factorial. It cannot remove every dependence on order.

## Why stopping can preserve the winner

For each view and each alternative let the contribution lie between 0 and 1. After k views the largest running total leads the second by d. There are r = n − k views left. Any individual challenger can gain at most r over the current leader. If d > r, the winner cannot change even in the worst case. The code includes a small numerical guard and never stops on equality. This applies to bounded probabilities and label votes. It does not apply to raw logits.

For example, after three votes for the same content among four views, the fourth vote can give the strongest challenger one point. The winner stays ahead. After two votes for one answer and one vote for another, a tie remains possible and the last call is needed.

This is a deterministic statement **conditional on the same prefix of actual scores**. It preserves the winner of the complete bounded ensemble, not the calibrated probability, the final margin or the winner of the raw-logit comparison. Rerunning a nondeterministic model can change the visible prefix. A mathematically fixed winner can still be factually incorrect. The method is a conventional early decision rule. Its utility is measured through calls avoided against the full ensemble and checked separately against the cost of a single response.

## Reliability

For each model and strategy, a separate one-dimensional monotone logistic recalibration predicts the event that the selected answer is correct. The predictor uses the standardized log-odds of a support score with clipping and a nonnegative slope. For single, adaptive and balanced GGUF predictions this score is the largest softmax probability of the aggregated logits. The bounded and probability CLI profiles use the lower bound on the final winning margin. A margin is not a probability of correctness. A text vote share may carry almost no information, especially for single calls. A constant feature gives an almost constant estimate.

We report Brier scores for the first three strategies. The score is mean squared error against 0/1 correctness, lower is better. The constant predictor uses the development success rate. The primary metric remains accuracy over every item. The 60 development labels are a small sample. Treat confidence estimates as tentative and refit on representative data. A profile stores hashed training questions to detect identical normalized evaluation prompts. Hashes are not anonymization. Do not share profiles learned from sensitive prompts. The HTTP identity records the model name and origin. It cannot detect replacement of weights behind a reused alias.

## Cost measurements

Collection used a shared CPU environment with six inference threads, one BLAS thread, Linux x86-64, Python 3.12.16 and llama-cpp-python 0.3.38. The context was 1,024 tokens. Each call tokenizes its prompt and reuses an identical prefix when available. Model load is excluded. Recorded per-view costs include actual model computation. Some collection time overlapped other CPU work. Summing costs of retained views is a **replay estimate**. A separate live comparison runs single, probability and bounded as stand-alone requests on 20 fixed Qwen 1.5B items. Each starts from the fixed system prefix. Order alternates between forward and reverse. The timing interval uses 20,000 paired resamples of the ratio of total elapsed times. Hardware, batching, server overhead and GPU parallelism can change the outcome.

## Documents and independent checks

The synthetic records are explicitly artificial. They test code extraction, not industrial control. They are never sent to real devices. A missing, unsupported or ambiguous field is a review outcome. An accepted wrong value is a separate failure. Each checked generation can use at most two attempts and a truncated result is rejected.

1. In the 110-case pilot, the unfiltered generator, the copy check and an unsafe historical shortcut shared the same generated responses. The shortcut assumed that a sole matching token was active. It accepted ten obsolete values. Its implementation is confined to the historical comparison in the research folder.
2. On 80 separate items, the input contract was tightened. A positive status and a unique anchor are required. The grammar accepts declared current and historical markers, rejects unknown clauses and detects contradictory statuses. The set includes eight answerable examples outside the grammar.
3. On 96 further synthetic records, two confirmation prompts were run in alternating order against Qwen2.5 0.5B on a real Ollama server in JSON mode. Both first use the explicit grammar. The original prompt shows the full document and value pattern. The focused prompt removes distractors and shows only the selected record, without the identifier. Both must match the independent rule to be accepted. A rules-only baseline is always shown. These observations cannot establish an improvement on arbitrary prose. The controls are partly solved by construction. The practical choice for this declared input format is the rule alone.

No experiment shows that a model can safely perform unattended work, answer every possible question, or reliably self-correct unconstrained text.

## Background and attribution

Prior work motivates this release. The scientific contribution claimed here is an auditable implementation and local comparison, not priority for permutation, early stopping or calibration.

- [Pezeshkpour and Hruschka, Large Language Models Sensitivity to the Order of Options in Multiple-Choice Questions](https://arxiv.org/abs/2308.11483)
- [Zheng et al., Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882)
- [Guo et al., On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- [MMMLU by OpenAI](https://huggingface.co/datasets/openai/MMMLU)
- [Ollama chat API](https://docs.ollama.com/api/chat) and [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
