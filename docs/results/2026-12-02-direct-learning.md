# Teaching a model when to write

The model learned **some useful timing**. With the same number of writes, its choices beat shuffled choices in all six runs on ordinary streams and five of six on long-delay streams. Most of the gain over random half-writing came from writing more often. A dictionary still made the most accurate predictions.

The original release tested whether a compact audit could measure a write's downstream effect. Its full-size policy used a linear model fitted to those measurements. This follow-up trained the binary write policy directly from the audit. We fixed the comparisons and spending rule before running the experiment. [Original result](2026-12-02-development.md) · [Research and protocol](../superpowers/specs/2026-12-02-direct-learning.md) · [Implementation plan](../superpowers/plans/2026-12-02-direct-learning.md)

## What did the model learn?

On ordinary streams, writing at random half the time gave a prediction loss of 1.923. The trained gate wrote 83.8% of the time and reached 1.187. Shuffling those decisions across the same episode, preserving every draw's write count, gave 1.237. Of the 0.735 total improvement, 0.049 came from the choice of positions compared with that shuffle. On the long-delay test the corresponding gains were 0.730 total and 0.041 for placement.

Each column below averages six independently trained replicates on held-out key families. Lower loss in nats per query is better. Accuracy is the share of queries answered correctly. Each learner received the same 48 updates and 384 training episodes per replicate.

| Policy at 48 updates or fixed control | Ordinary loss | Long-delay loss | Ordinary accuracy | Long-delay accuracy |
|---|---:|---:|---:|---:|
| Count dictionary with stable key IDs | 0.481 | 0.498 | 90.8% | 90.6% |
| Continuous gate, trained through the full episode | 0.788 | 0.888 | 80.9% | 78.3% |
| Trace-PG weights, using fractional writes | 0.879 | 0.970 | 78.5% | 75.8% |
| Always write | 0.996 | 1.072 | 76.6% | 74.0% |
| **Trace-PG, sampled binary writes** | **1.187** | **1.273** | **73.4%** | **70.8%** |
| Same binary writes, positions shuffled | 1.237 | 1.315 | 72.5% | 70.0% |
| Derivative credit, sampled binary writes | 1.420 | 1.506 | 69.6% | 67.0% |
| DisARM, sampled binary writes | 1.493 | 1.580 | 68.1% | 65.6% |
| Random half-writes | 1.923 | 2.004 | 60.2% | 57.7% |

Trace-PG beat derivative credit and DisARM in every replicate in both conditions after 48 updates. Using Trace-PG's own predicted probabilities as fractional write strengths improved loss in every replicate. That change required no retraining. The separately trained continuous gate did better still. The count dictionary can look up an item by its public ID and maintain decayed class counts within the same mutable-array budget.

## What did equal fitting time buy?

Each replicate gave every learner the time taken by its fastest learner to finish 48 updates. Budgets ranged from 1.674 to 1.776 seconds. Each method used its last completed update within that budget. The clock covered fitting on compiled episodes, including audit or rollout work and optimization. Shared tape generation, snapshot copies and evaluation are included in the 102.9-second total experiment time.

| Learner | Completed updates | Ordinary loss | Long-delay loss |
|---|---:|---:|---:|
| Continuous gate | 27–30 | 0.829 | 0.934 |
| DisARM | 48 | 1.493 | 1.580 |
| Derivative credit | 23–24 | 1.723 | 1.813 |
| Trace-PG | 18–20 | 1.743 | 1.830 |

Trace-PG's mean loss was higher than each of the other trained methods under the time limit on this CPU implementation. Its ordinary paired gain against DisARM went from +0.305 after 48 updates to −0.250 at equal fit time.

## How consistent were the differences?

Entries give **comparator loss minus binary Trace-PG loss**. Positive favors Trace-PG. Each range covers the smallest and largest paired difference across six training runs.

| Comparator | Ordinary mean [range] | Long-delay mean [range] |
|---|---:|---:|
| Derivative, 48 updates | +0.233 [+0.161, +0.339] | +0.232 [+0.171, +0.348] |
| DisARM, 48 updates | +0.305 [+0.193, +0.595] | +0.306 [+0.179, +0.579] |
| Same count, shuffled | +0.049 [+0.004, +0.110] | +0.041 [−0.003, +0.104] |
| Always write | −0.191 [−0.223, −0.157] | −0.202 [−0.216, −0.183] |
| Continuous, 48 updates | −0.400 [−0.435, −0.335] | −0.386 [−0.430, −0.352] |
| Dictionary | −0.707 [−0.780, −0.629] | −0.775 [−0.861, −0.728] |
| Derivative, equal fit time | −0.020 [−0.067, +0.029] | −0.017 [−0.063, +0.026] |
| DisARM, equal fit time | −0.250 [−0.360, −0.007] | −0.250 [−0.379, −0.011] |
| Continuous, equal fit time | −0.914 [−0.957, −0.869] | −0.896 [−0.927, −0.858] |

## Decision and scope

**Close the direct-learning experiment at this scale.** Trace-PG finished ahead of the two other binary learners after 48 updates in all six runs. It missed the prespecified spending threshold against always writing, continuous learning and the dictionary, and lost the equal-time comparisons. The compact audit remains independently useful for answering what an individual write changed.

The six runs used 16 held-out episodes per condition and replicate, 120 queries per episode, and four action draws for each stochastic score. The two conditions share the held-out codebook, observations and random draws within each replicate. They test sensitivity to query delay on a single synthetic task. Results depend on the fixed learning rate, update budget, architecture, access to stable IDs and absence of a write-cost penalty. The measured implementation is commit `7658c1d`, using one PyTorch CPU thread, arm64 macOS, Python 3.11.5, NumPy 1.26.4 and PyTorch 2.10.0.

All six paired differences for every row, per-update fitting times and 2,496 episode-level observations are included in the archive. The report command regenerated the published comparisons from those observations. As a separate check, replaying the first Trace-PG training run and scoring its first held-out episode with the original rollout code reproduced loss, accuracy and write rate exactly in both conditions. [Evidence ZIP](direct-learning-evidence.zip) · [Reproduction commands](../reproduce.md#reproduce-direct-learning)
