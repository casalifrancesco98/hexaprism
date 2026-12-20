# Six branches and a shared center

## Question and sample

Does a learned residual correction improve four-option accuracy over the same frozen Qwen model? The selected token is the highest-scoring letter. The primary comparison includes all 720 held answers. The interactive threshold is a separate analysis.

The source is [Italian MMMLU](../../docs/REPRODUCE.md). Row numbers start at zero after the header. See `models.py` and `benchmark_it.py` for digests. Normalized question text excludes 1,320 earlier items. Case and whitespace normalization cannot exclude paraphrases or pretraining overlap.

| Group | Size | Purpose |
|---|---:|---|
| fit | 600 | 480 for initial projections and 120 for rotation and branch reliability |
| protect | 360 | Learn the correction controller |
| validate | 120 | Select controller settings |
| unused | 240 | Exclusion only |
| test | 360 | First held cohort |
| replica | 360 | Second held cohort |

Each held cohort has 30 questions per subject in 12 subjects. Sociology, high school physics, college mathematics and public relations were absent from development. Complete items must have four distinct options and fewer than 340 characters across question and options. Sampling uses seed 420618. Both cohorts share model, corpus and hardware. This is an internal replication on balanced subjects. The sample does not represent live traffic.

The primary plan is in `plan.json`. Hashes in `freeze.json` were recorded before held inference. They provide no independent timestamp. Both cohorts ran without retraining. The model and controller receive no gold labels during inference.

## The four stages

The CPU callback reads a 1,536-dimensional residual state and intervenes on the final input token at the ends of blocks 12, 16, 20 and 24 of 28, numbered from one. The first prior state comes from block 8. Subsequent blocks process the modified state. Each write is checked. `inside41.py` supplies the reader with its earlier final intervention disabled. `inside42.py` implements the four writes.

1. Three branches read the final token’s current state, prior state and difference. Three others use the ends of option tokens with every fourth coordinate. Each input is normalized.
2. Ridge projections target a mixture of centered gold labels (80%) and Qwen probabilities at temperature 2 (20%). The first three branches produce four scores per item and the other three produce one per option. They share a single model.
3. Four centered scores have three degrees of freedom. An orthonormal tetrahedral basis maps them into 3D. A regularized Procrustes fit on 120 examples adds ten times the identity to the cross-correlation matrix. Each branch learns a rotation with determinant +1. Alignment to the reference initializes branch reliability.
4. All six normalized vectors converge at the center. Softmax weights use reliability and agreement with the shared direction. Later stages combine 75% current consensus with 25% previous consensus. The viewer plots branch weights, with an illustrative spatial layout.
5. A separate regression from normalized states to relative Qwen scores supplies intervention directions. Consensus determines the correction. Before scaling, its norm is capped at the smaller of 2.8% of the state norm and 1.8.

## Controller and controls

After block 12, a controller uses 22 state, vote, margin, agreement and norm features. It chooses one strength for all stages without reading final logits. Zero means observe, +0.35 means partial correction, +1 means full correction and −0.50 reverses half the correction.

All four actions were measured on 480 development examples. Ridge regression estimates benefit per action. Rewards combine +1 for a gain, a loss cost of 1, 1.5 or 2 and 0.4 times the change in gold probability at temperature 2. The 27 candidates vary loss cost, regularization and intervention penalty. Validation on 120 items uses gains minus 1.5 times losses plus the probability term. Ties favor the first candidate.

Each question shares its KV prefix across five conditions. The final token is recalculated in pseudorandom order. Block 8 must match across conditions. Every tenth case adds a neutral write check. Zero must match `base`, and +1 must match `full`. The learned `prism` vs `full` comparison measures the controller. `full` vs `fixed` tests learned rotations against identity. `single` intervenes only at block 12, changing cumulative strength too. The study does not identify an optimal number of branches.

## Analysis

Success required positive gains in each cohort and a pooled two-sided exact McNemar p below 0.05 for `prism` vs `base`. Switching between wrong answers contributes no gain. Intervals use 20,000 paired bootstrap resamples stratified by cohort and subject. Sparse discordance makes percentile intervals discrete. Secondary comparisons are exploratory without multiplicity adjustment.

`policy.py` fits logistic recalibration with nonnegative slope on the logit of the maximum four-letter probability. Calibration reuses the 480 controller development items. Held evaluation uses the 720 new items. A constant predicts development accuracy. Binary Brier error averages squared probability error for the chosen answer. `brier4` evaluates a different quantity, the full raw four-option distribution. `aux42.py` adds first-center consensus to baseline calibration and stores estimates in `secondary.json`. Always report coverage and residual errors with the prespecified 70% threshold.

`time42.py` compares warmed instances without a callback and with the controller and tracing disabled for the display. The first two items per subject and cohort provide 48 pairs. Pair order is shuffled and method order alternates. Timing starts at tokenization and ends at letter scores. Only the instruction prefix is reused. Installation, loading, warmup, calibration and display are excluded. The paired mean comparison uses 20,000 resamples. A speedup requires an interval wholly below zero.

The original Linux x86-64 run used an AMD EPYC 9V74 CPU, six inference threads, one BLAS thread, Python 3.12.16, NumPy 2.3.5 and llama-cpp-python 0.3.38. The original 600 fit activations were reused after ID and label checks. `cache42.py --fit` rebuilds them. The exploratory order check uses the third and fourth items per subject and cohort, rotating ABCD to BCDA. `order_plan.json` fixes the subset. `order_check.json` stores the measured scores.
