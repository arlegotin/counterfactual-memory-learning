# Reproduce the experiment

Use native arm64 Python 3.11 with the verified dependency lock. The benchmark runs on CPU with one PyTorch thread. The probe also checks Apple MPS when the system exposes it.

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

The smoke run fits a Trace-PG gate for two updates and scores the resulting policies. The headroom run compares a restricted utility model with simple rules, a trained continuous gate and bounded dictionaries across two independent key families. It also checks exactness and measures the compact and dense audit paths.

Use a fresh output directory for each run. After an interrupted training run, repeat its pilot command with `--resume`. Recovery reads the last completed batch and discards uncommitted metric rows. The seed namespaces derive from the recorded configuration and episode identities.

The headroom report rebuilds the comparison from the episode ledger. Each run directory also holds the fitting and selection ledger, sampled credit records, profile blocks and source fingerprint. [Recorded development result](results/2026-12-02-development.md)

## Reproduce direct learning

The follow-up command trains four learners on identical streams. Six independent initializations and codebook pairs, 48 updates per learner and four binary draws per evaluation episode are fixed in the protocol.

```bash
.venv/bin/python -m cml direct --out artifacts/direct
.venv/bin/python -m cml report --input artifacts/direct --out artifacts/reports/direct
```

To inspect the published numbers without training, extract the recorded observations and regenerate the tables.

```bash
.venv/bin/python -m zipfile -e docs/results/direct-learning-evidence.zip artifacts/published-direct
.venv/bin/python -m cml report --input artifacts/published-direct --out artifacts/reports/published-direct
```

`episodes.jsonl` contains one row per replicate, episode, condition, comparison budget and method. Its scores average the recorded number of action draws. `run.json` contains the configuration, key-family seeds, source fingerprint and every cumulative fitting time. `summary.json` contains the method means and all six paired differences for each comparison. Matching fitting time can select different checkpoints on another machine. [Research and fixed protocol](superpowers/specs/2026-12-02-direct-learning.md)
