# Hexaprism

Hexaprism is a Python toolkit for studying how the order of answer choices affects local language models. It tests the same question with the options in different positions, maps the scores back to the original answers, and measures when the model can stop early.

## When can the model stop?

Consider a question with four possible answers. Rotate the choices four times so that each answer appears once in each position. After every pass, sum the probabilities assigned to each answer by content.

If the leading answer is ahead of every other answer by more than the number of passes left, it cannot lose. Each remaining pass can narrow the gap by at most one. For example, with one pass left and a lead of 1.2, the fourth pass cannot change the winner. With a lead of exactly 1, a tie is still possible, so the conservative rule continues.

This guarantee applies to bounded contributions such as probabilities and votes. It assumes the same per-pass scores and says nothing about whether the winning answer is correct. Raw model scores require a separate analysis.

## Benchmark results

Three models each answered the same 320 short Italian multiple-choice questions from ten MMMLU subjects. The table counts correct answers out of 320. The last column compares early stopping with running all four probability passes.

| Model | First pass | Mean raw score | Mean probability | Early stopping | Calls saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 134 | 133 | 138 | 138 | 147 / 1,280 |
| Qwen2.5 0.5B | 91 | 97 | 93 | 93 | 41 / 1,280 |
| SmolLM2 360M | 79 | 82 | 83 | 83 | 0 / 1,280 |

The early stopping rule reproduced all **960 decisions** from full probability aggregation on the recorded scores. It avoided 188 of 3,840 calls (4.90%). Savings varied by model.

The primary accuracy comparison on Qwen2.5 1.5B found 133 correct answers with mean raw scores versus 134 with one pass. The difference was −0.31 percentage points (95% interval −5.63 to +5.00). The experiment did not establish an accuracy improvement.

## Runtime

A separate CPU timing test used Qwen2.5 1.5B, 20 questions, three runs per question, and a cached instruction prefix. Mean times were 526 ms for a single pass, 1,442 ms for four complete passes, and 1,318 ms with early stopping. The measured reduction relative to four passes was 8.62%. A single pass remained the fastest option.

## Release status

This page summarizes the research behind Hexaprism 1.0. The Python package and reproducibility files are pending publication.
