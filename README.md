# Counterfactual Memory Learning

**What if a model had skipped one memory write?** This experiment measures how that decision changes later predictions, then tests whether the model can use that feedback to choose better writes.

| Question | Result |
|---|---|
| Can we measure what one write changed? | Yes. A compact audit matched full replay within **4.57 × 10⁻⁸** nats per query using **3 KiB vs. 128 KiB** of alternative state. About half the measured effect arrived more than 64 events later. |
| Did the model learn when to write? | Yes, modestly. With identical write counts, its choices beat shuffled choices in **6 of 6** runs on ordinary streams and **5 of 6** on long-delay streams. Most of its improvement came from writing more often. |
| What worked best? | A simple dictionary answered **91%** correctly on ordinary streams with stable item IDs. A trained continuous gate reached **81%** and the learned binary gate **73%**. The binary gate beat two other binary learners at equal updates, but lost that lead at equal fitting time. |

The proof of concept is complete. It delivers a verified way to audit individual writes. The learning results favor the simpler dictionary on this synthetic task.

[Learning results and data](docs/results/2026-12-02-direct-learning.md) · [Audit measurements](docs/results/2026-12-02-development.md) · [Run it locally](docs/reproduce.md)
