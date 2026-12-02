# Counterfactual Memory Learning

**What if a model had skipped a memory write?** This proof of concept uses a compact audit to measure how flipping that one decision changes later predictions, with all later decisions held fixed.

| What we tested | What we found |
|---|---|
| Can we get the same answer with less memory? | Yes. The compact audit matched dense replay within **4.57 × 10⁻⁸ nats/query** using **3 KiB vs. 128 KiB** of alternative state. |
| Does the compact audit run faster? | On one CPU test with eight audited writes, the median was **12.20 ms vs. 14.14 ms**. |
| Did the tested policy learn what to remember? | It beat random writes in one held-out group and lost in the other. A simple dictionary scored best in both groups on the synthetic task with stable IDs. |

About half the measured effect, by absolute change in prediction loss, arrived more than 64 events after the write. The full-size learning study tested a utility model fitted to audit labels. It reached the planned stopping point, and the separate Trace-PG learner ran in a two-update smoke test. [Full results](docs/results/2026-12-02-development.md)

## Reproduce the local experiment

The full development run took about 48 seconds on the tested Mac. [Setup and commands](docs/reproduce.md) · [Experiment design](docs/superpowers/specs/2026-12-02-trace-cf-poc-design.md)
