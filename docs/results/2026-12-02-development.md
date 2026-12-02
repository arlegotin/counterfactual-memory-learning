# Fixed-representation development result

The local proof of concept reached its planned stopping decision. The compact auditor reproduced the effect of individual writes at a fraction of the alternative-state storage. The restricted utility model improved on random half-write decisions in one held-out family and lost in the other. The cue rule and the decayed-count dictionary beat it in both families. The larger learning comparison depended on consistent held-out headroom. [Design and stopping rule](../superpowers/specs/2026-12-02-trace-cf-poc-design.md#which-comparisons-buy-an-answer)

## Full-size comparison

Each column averages 32 held-out episodes from one codebook family. The 512-event episodes scored 120 queries each. Gate fitting and utility fitting use the opposite family, with a third independent 32-episode bank for calibration and selection. All methods use the same test tapes inside each family. Lower loss is better.

| Method | Fold A NLL | Fold B NLL | Mutable array bytes |
|---|---:|---:|---:|
| Decayed-count dictionary | 0.51900 | 0.49415 | 18,384 |
| Last-class dictionary | 0.93337 | 0.90908 | 5,120 |
| Continuous gate, full BPTT | 0.86998 | 0.84355 | 18,432 |
| All-write delta memory | 1.02022 | 0.96241 | 18,432 |
| Cue rule | 1.14682 | 1.11845 | 18,432 |
| Rate-matched random writes | 1.68567 | 1.41661 | 18,432 |
| Restricted linear utility model | 1.96573 | 1.25304 | 18,432 |
| Random half-write reference | 1.95532 | 1.92553 | 18,432 |
| Never write | 3.46574 | 3.46574 | 18,432 |

NLL is in nats per query. The utility model's paired reductions versus the half-write reference were −0.01041 and +0.67250. Its reductions versus the cue rule were −0.81892 and −0.13458. The decayed-count dictionary achieved 89.9% and 90.6% accuracy. Stable public key IDs are part of the task and give the dictionaries direct lookup. This comparison therefore supports a local choice under that information contract.

Validation selected `beta=.5`, per-event `lambda=1` and reader scale 16 under the shared half-write calibration. Both continuous gates selected the last checkpoint at learning rate .003 after 12 complete passes over their training bank. Their validation curves were still improving. Their scores describe the completed development budget. Including all candidate searches and evaluation, the verified CPU run took 47.97 seconds. Timed method rollouts used compiled tapes and included metric bookkeeping.

The held-out scores are descriptive. Two codebook families give two fold results. The 7,680 held-out queries do not supply 7,680 independent training replicates. The two-update Trace-PG smoke run established mechanics and recovery. The full-size headroom study used a linear utility policy fitted to finite audit labels as the information diagnostic. An equal-cost full-size Trace-PG learning claim would require the later study and a protected design.

## Audit evidence

For three warmed, paired CPU timing blocks on one full-size tape with eight audited writes, the compact and dense effects agreed within `4.57e-8` nats per query. Median audit time was **12.20 ms compact** and **14.14 ms dense**. Projected trace vectors held **3 KiB**, compared with **128 KiB** for the dense alternative matrices. These byte counts cover the differing audit state. The timing covers one shape, one tape and one CPU thread.

Across the two training folds, 50.5%–56.0% of absolute paired-loss change across audited query terms accrued more than 64 events after the anchor. At the selected decay, a 64-event cutoff would discard substantial measured effects.

CPU and MPS passed the fixed-input operation probe. On a separate full-size tape, the MPS compact audit agreed with CPU dense replay to within `5.67e-8` nats per query with implicit fallback disabled. This establishes parity for the sampled tape and tested operations. The cost comparison used CPU throughout.

## Reproduction and implementation choices

The measured implementation is anchored at commit `feb20bd`. The verified environment used arm64 macOS 26.7.1, Python 3.11.5, NumPy 1.26.4 and PyTorch 2.10.0 from the dependency lock. The full suite passed 26 tests from a clean environment. The three embedded blueprint scripts also passed. Two anchor runs reproduced all 18 scientific comparison rows and all 96 bank hashes exactly.

- Run directories `artifacts/headroom-verified` and `artifacts/smoke-verified` contain the local scientific ledgers and checkpoints. The report command validates the episode ledger and regenerates the tables. The backend checks live in `artifacts/environment-verified`.
- Checkpoints publish at effective-batch boundaries. Replay derives action, anchor and evaluation draws from recorded episode identities. Recovery charges discarded work, rejects concurrent writers, and preserves committed audit references.
- The spec's initial validation grid was extended for the ridge penalty and continuous-gate learning rate. The expanded run retained the failed two-fold gate. A full-size CPU execution and MPS parity check provided a common timing backend and a separate numerical backend comparison.
- Tasks 1–6 ran through the development stop. The decision leaves the larger learner comparison, expanded system methods and protected analysis conditional on new evidence. This preserves the ability to investigate mechanism or transfer under a separately justified workload.

[Reproduction commands](../../README.md#reproduce-the-local-experiment) · [Implementation plan](../superpowers/plans/2026-12-02-trace-cf-poc.md)
