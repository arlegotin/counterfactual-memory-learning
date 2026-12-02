# Counterfactual Memory Learning

A local proof of concept for learning when to write an observation into a small matrix memory. A compact audit tracks how flipping one write changes future query loss, holding later decisions fixed. The same test can replay a dense alternative memory as an independent comparison.

The restrictive controller uses public, action-independent observations. The first experiment tests whether audited effects are learnable under that restriction and whether a simpler method already performs well on the exact-ID workload. Read the [design](docs/superpowers/specs/2026-12-02-trace-cf-poc-design.md) and [implementation plan](docs/superpowers/plans/2026-12-02-trace-cf-poc.md).

## Reproduce the local experiment

Use native arm64 Python 3.11 for the verified lock. The package also supports compatible NumPy and PyTorch releases declared in its metadata. The experiment commands run on CPU with one PyTorch thread. The backend probe tests MPS where the operating system exposes it.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pytest -q
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m cml probe --out artifacts/environment
.venv/bin/python -m cml pilot --config configs/smoke.json --methods trace_pg --out artifacts/smoke
.venv/bin/python -m cml headroom --config configs/anchor.json --out artifacts/headroom --cap-seconds 7200
.venv/bin/python -m cml report --input artifacts/smoke --out artifacts/reports/smoke
.venv/bin/python -m cml report --input artifacts/headroom --out artifacts/reports/headroom
```

Use a fresh output directory for each run. After an interrupted training run, repeat its pilot command with `--resume`. Recovery reads the last completed batch and discards any uncommitted metric rows. The seed namespaces derive from the recorded configuration and episode identities.

The headroom report contains held-out loss, accuracy, bounded array state and compiled-tape evaluation times across two independent codebook families. It rebuilds scientific tables from the episode ledger. The run directory also holds the fitting and selection ledger, sampled credit records, profile blocks and source fingerprint. See the [recorded development result](docs/results/2026-12-02-development.md).
