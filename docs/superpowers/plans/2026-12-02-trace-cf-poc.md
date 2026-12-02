# Counterfactual Memory Learning Implementation Plan

> **For agentic workers** — Use `superpowers:executing-plans` for native execution or `superpowers:subagent-driven-development` for task-by-task delegation. Check off a step after its evidence exists.

**Goal** — Produce a reproducible local answer about the cost and usefulness of exact finite write credit. The first decision is whether the task has enough learnable headroom to spend on a larger comparison.

**Architecture** — One local Python package owns the event clock, learner-visible information, and episode scores. An independent NumPy dense oracle and a small PyTorch learner meet at an explicit action tape. A single CLI drives development and, if justified, protected evaluation.

**Tech stack** — Python, NumPy, PyTorch, pytest, standard-library argparse/JSON/CSV and NPZ. Add SciPy at the statistical analysis milestone. Use CPU float64 as the reference and float32 for learning.

**Spec** — Read the [project specification](../specs/2026-12-02-trace-cf-poc-design.md) and its [source blueprint](../../blueprint.md). All source files, commands and run artifacts below are implementation targets. The appendix scripts currently live inside the blueprint.

## Global constraints

- Predict from pre-write memory, release the label, score old traces, then apply that event's update. Real query events apply decay. Padding is an identity. Raw counts advance on every observation.
- Use `D_t = sum_future(d_t,s)/Q` for `episode_Q`, where `Q` counts all scored queries in that episode. Store both the raw sum and this once-normalized target. Keep `window_H` and `truncated_Q` separate.
- Use `pi=min(K,Nw)/Nw` for a sampled candidate. Average the gate surrogate over effective episodes once. Collect, compute and apply one update at one snapshot. Evaluate with auditing disabled.
- Keep anchor `T=512, dk=dv=64, C=32, Nkeys=256, A=128, K=8, B=16`. Smoke uses `T=64, dk=dv=8, C=4, Nkeys=16, A=8, K=2, B=2` and two updates. Start at `beta=.5, lambda=.995`.
- The first anchor headroom pass has a configurable 7,200-second spending cap. A cap, smoke run or pilot establishes no performance claim by itself. Protect test namespaces until a feasible comparison has a frozen manifest.
- Use common exogenous data within each outer replicate, independent banks across replicates, and one loss difference per replicate for inference. Every reported number must resolve to a run ID, its inputs, policy mode and budget.

## Review focus

| Failure likely to survive a happy-path demo | Test owner |
|---|---|
| An action or unreleased label enters later gate features through a counter, cache or input | Task 2 flips the action and edits private data while keeping public observations fixed. |
| A rejected, late or adjacent anchor picks up the wrong sign, denominator or event | Task 3 compares both forced actions, all three denominators, query decay and padded tails with independent dense replay. |
| A sparse, variable-size batch silently changes the shared-parameter gradient scale | Task 4 enumerates action tapes and anchor subsets for different candidate counts and changes the microbatch size. |
| Restart repeats an optimizer step, leaves duplicate metrics or reuses stale labels | Task 5 interrupts on both sides of checkpoint publication and compares a full resumed CPU run with an uninterrupted one. |
| A report both tunes and tests on the protected bank, or counts policy draws as training replicates | Tasks 9–10 reject manifest drift, test nested aggregation and run a paired A/A analysis. |

## File map and execution order

| Files to create | Responsibility |
|---|---|
| `pyproject.toml`, `requirements.lock.txt`, `cml/__init__.py`, `cml/__main__.py`, `cml/config.py`, `configs/{smoke,anchor}.json` | Installable package, a single CLI and validated presets. Extend the CLI in the task that delivers each command. |
| `cml/environment.py`, `cml/memory.py` | Backend operation probes, memory update, read clock and fixed affine/nonlinear test heads. |
| `cml/stream.py`, `cml/audit.py` | Public stream, private feedback, raw history, independent dense branches, compact trace and typed audit records. |
| `cml/learn.py`, `cml/train.py`, `cml/baselines.py` | Gate losses, frozen-batch training, shared evaluation loop, simple and ordinary comparators. |
| `cml/records.py`, `cml/study.py`, `cml/report.py` | Atomic local records, experiment selection, paired statistics and report generation. Only a broad comparison needs `cml/alternatives.py`. |
| `tests/test_{probe,stream,audit,learn,resume,headroom,pilot,alternatives,design,report}.py` | The acceptance tests below. Add each file with its owning task. |

**Tasks 1–5** deliver a recoverable end-to-end demonstrator. **Task 6** delivers the first scientific spending decision. Stop there and generate the report if the evidence calls for it. **Task 7** measures learning or the remaining auditor question. **Task 8** applies only to a broad system comparison. **Tasks 9–10** turn a justified pilot into protected evidence. Keep one package and ordinary functions until a second real use requires another interface.

### Task 1 — A reference recurrence and a faithful local backend

**Files** — Create the package/lock, `cml/__main__.py`, `cml/environment.py`, `cml/memory.py` and `tests/test_probe.py`.

**Interfaces** — `delta_step(M, k, v, a, lam, beta) -> Tensor` supports leading batch dimensions with `M[...,dv,dk]`. `probe(out: Path) -> dict` writes `environment.json` and operation results. Keep the NumPy reference arithmetic independent of the Torch implementation.

- [ ] Discover architecture, OS, memory, disk, interpreter and thread settings. Create a project venv with a native interpreter that supports compatible released NumPy and PyTorch wheels. Install those plus pytest in the venv and verify `python -c "import numpy, torch, pytest"`. Use its Python for all commands below. Preserve system Python and record exact resolved versions and dependency notices.
- [ ] Write `test_delta_clock_and_dtype`, `test_rectangular_state` and `test_backend_probe`. From scalar zero a unit write gives 1, a real query reads 1 before decay of .5, and the next read is .5. Test unequal key/value dimensions, missing MPS and a deliberately failed accelerator operation.
- [ ] Run `python -m pytest -q tests/test_probe.py` and observe the missing package/operation fail.
- [ ] Implement the recurrence and pre-write read. Write the package metadata and tested dependency lock. Probe batched matmul, masks, outer products, normalization, CE, the gate, full-recurrence backward, Adam, RNG and checkpoint round-trip. Test MPS float32 in a fresh process with `PYTORCH_ENABLE_MPS_FALLBACK=0`. Keep CPU float64/float32 usable independently.
- [ ] Run the test and `python -m cml probe --out artifacts/environment`. Inspect fixed-CPU-tape state, logits, losses and gradient errors. Use `norm(error)/max(1,norm(reference))` with initial limits `1e-10` and `1e-4`. Check cosine agreement for nonzero gradients and explicit zero gradients. Record every failed operation and the selected usable backend.
- [ ] Commit this passing reference and probe as one change.

### Task 2 — The stream, feedback release and observable history

**Files** — Create `cml/config.py`, both JSON presets, `cml/stream.py`, `tests/test_stream.py`.

**Interfaces** — `load_config(path: Path) -> Config`. `make_episode(cfg, *, split, replicate, bank, episode_id) -> Episode` deterministically returns public events plus separate feedback and private annotations. `features(event: PublicEvent, history: RawHistory, T: int) -> Tensor` reads history before `history.observe(event)`. Only public events and raw history reach a gate. Enumerated unit fixtures may construct shorter tapes directly.

- [ ] Write `test_anchor_counts`, `test_ticket_truth_changes`, `test_heldout_families`, `test_private_fields_and_action_flip` and `test_control_workloads`. Assert anchor `(Q,Nw,F)=(120,392,101)` and smoke `(8,56,17)`. Force two tickets for one key, a stale ticket with a changed truth, a tied due time and a fallback from observed keys. Verify rejected observations still change raw counts, query answers never do, and a private-field edit leaves policy inputs identical.
- [ ] Run `python -m pytest -q tests/test_stream.py` and observe the missing stream contracts fail.
- [ ] Implement the exact distributions and schedule in blueprint §5.1, the public field whitelist and the three history scalars in the spec. Derive named seed streams using SHA-256 over an unambiguous encoding. Assert `T>32`, `(T-32)%4==0`, `C<=dv`, valid probabilities, active subset size and nonzero keys in the main generator. Split codebook family seeds from per-episode truth seeds. Implement clean orthogonal recall, the strict independent-target control and the long-delay parameter override. Keep the bank seed and the generator/config digest with each episode.
- [ ] Run the tests and repeat episode generation in fresh processes with different `PYTHONHASHSEED`. Expect identical public/feedback digests for a fixed namespace, distinct reserved namespaces, perfect clean all-write recall under unit coefficients and analytically equal binary losses on the strict control. Measure requested versus realized delays only on development.
- [ ] Commit the stream, fixtures and presets.

### Task 3 — Replay one flipped write and match it with a compact trace

**Files** — Create `cml/audit.py`, `tests/test_audit.py`. Extend `cml/memory.py` with the fixed reader.

**Interfaces** — `select_anchors(candidate_indices, K, rng) -> (indices, pi)` returns empty indices and `pi=None` when there are no candidates. `audit_episode(ep, actions, anchors, *, pi, cfg, engine, target_kind, H=None, snapshot_id) -> list[AuditRecord]`. Engines are `dense`, `trace` and `derivative`. Records carry `anchor, action, h, pi, raw_sum, denominator, effect, target_kind, H, n_scored, right_censored, snapshot_id` and an episode ID. For fixed windows with zero-based real indices use `right_censored = anchor + H >= T`. Keep factual and alternative head evaluations available for error diagnostics.

- [ ] Write `test_signed_single_write`, `test_multiple_anchors_and_padding`, `test_horizons_and_zero_cases`, `test_fractional_mean` and `test_feedback_counterexample`. With unit scalar write/read, logits `[M,0]` and target 0, both factual actions must recover `log(2)-log1p(exp(-1)) ≈ .37988549`. Target 1 gives `−.62011451`. With one later query and `H=64`, expect `raw_sum/64` only for `window_H`.
- [ ] Run `python -m pytest -q tests/test_audit.py` and observe the missing audit paths fail.
- [ ] Implement independent dense NumPy accept/reject branches with their own residuals. For fair timing add a Torch `dense` engine that shares the factual path and batches one alternative matrix per selected anchor. Check both Torch engines against NumPy. In the trace engine score old traces, apply the factual update, advance old traces, then insert the new trace. Include stable CE, cached `W@u`, independent fixed CPU action/anchor tapes and the factual-endpoint derivative. Record all three label kinds. Sweep simultaneous/adjacent anchors, collinear and repeated keys, zero correction, decay zero/one, empty candidates, `Q=0`, a last-event anchor, reset, padding and a nonlinear head. Reject incompatible controls or recurrence families at the compact-audit boundary.
- [ ] Run the tests on CPU and repeat parity on any backend selected for learning. Extract Appendix B's three scripts into a temporary directory, run them with the resolved NumPy and save their JSON plus actual host metadata. Expect full dense/compact state, read and effect parity within Task 1 bounds, `+.875/−.625` for fixed/reactive feedback, an exact affine Jensen check on tiny enumerations and the nonlinear counterexample outside its assumptions. Verify the flip leaves all subsequent restricted actions unchanged with shared uniforms.
- [ ] Commit both auditors and their independent checks.

### Task 4 — Train a gate at one frozen snapshot

**Files** — Create `cml/learn.py`, `cml/train.py`, `tests/test_learn.py`.

**Interfaces** — `Gate(F, width=32)` produces logits or unbounded standardized utility. `gate_loss(p, effects, inclusion, B) -> Tensor` consumes flat sampled anchors. `fit_batch(state, episodes, cfg, *, method, microbatch) -> BatchMetrics` advances exactly one snapshot. `score_episode(state, ep, *, method, mode, uniforms) -> EpisodeScore` returns loss sum, correct count, query/candidate/accept counts and slices. The evaluation loop owns feedback release.

- [ ] Write `test_ht_shared_weights`, `test_dense_and_trace_update`, `test_regression_scaling`, `test_full_continuous_bptt` and `test_no_auditor_at_inference`. Register a failing auditor stub on the inference path. Assert one step/snapshot per effective batch, unchanged old targets, equal full/microbatch gradients and the correct update sign for either factual action.

  ```python
  def test_gate_loss_sign_and_scale():
      z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
      effects = z.new_tensor([0.4, -0.2])
      inclusion = z.new_tensor([0.5, 1.0])
      loss = gate_loss(z.sigmoid(), effects, inclusion, B=2)
      (gradient,) = torch.autograd.grad(loss, z)
      torch.testing.assert_close(gradient, z.new_tensor([-0.1, 0.025]))
  ```
- [ ] Run `python -m pytest -q tests/test_learn.py` and observe the absent learning contracts fail.
- [ ] Implement Trace-PG, matched derivative, Trace-Reg and native continuous full BPTT. Collect binary events and audit labels detached, then recompute probabilities for the surrogate at that snapshot. For the continuous comparator keep the graph through the full episode. Fit Trace-Reg once per fresh batch with an inclusion-weighted mean loss, using the spec's frozen training-only scaler, initialization and exploration rule. Snapshot the scaler and temperature. Implement stochastic, deterministic and eligible fractional evaluation, including a zero-anchor contribution that can share a batch with nonempty episodes.
- [ ] Verify a nontrivial independent gradient fixture. Use scalar memory, `q=k=1`, logits `[M,0]`, `lambda=.97, beta=.7`, gate `sigmoid(.18−.34*x)`, and `K=2`. Observations are triples `(time,x,value)`, queries pairs `(time,class)`, and times start at zero.

  | Episode | Observations | Queries |
  |---|---|---|
  | A | `(0,1,1), (1,−.5,−1), (3,.25,1)` | `(2,1), (4,0)` |
  | B | `(0,−1,−1), (2,.75,1), (3,−.25,1), (5,.5,−1)` | `(1,0), (4,1), (6,0)` |

  Enumerate all binary tapes and all uniform two-anchor subsets per episode. Average episodes equally. Expect `J=.758740650525` and gradient in bias/weight order `(.016852993446,.004438869631)`. Central differences at `1e-5` must agree to `1e-9` on CPU float64. This detects a second division by `K`, by `Q`, or weighting episodes by their candidate count. Enumerate Jensen equality of mean **states**, the inequality for expected CE, and both endpoints of the finite/tangent sign counterexample.
- [ ] Rerun the tests. With the same initialization, tapes, anchors and optimizer expect dense-PG and compact-PG parameter updates to match. Verify threshold tie rejection, a negative regressor prediction, constant-target scaling, fractionalized checkpoint evaluation and immediate pre-write scoring for all modes. Commit the passing learners.

### Task 5 — A recoverable two-update demonstration and report

**Files** — Create `cml/records.py`, `cml/report.py`, `tests/test_resume.py` and a root `README.md` with the smoke and recovery commands. Extend `cml/train.py` and the CLI.

**Interfaces** — `save_batch(run_dir, state, metric_index, budget) -> Path`, `resume(run_dir, expected_hashes) -> FitState`, `render_report(input_dir, out_dir) -> Path`. Commands `pilot --config PATH --methods NAME ... --out DIR [--resume]` and `report --input DIR --out DIR`. For smoke, `pilot` needs no headroom record.

- [ ] Write `test_interrupt_and_resume`, `test_hash_mismatch` and `test_two_update_smoke`. Interrupt mid-batch, after metric append but before checkpoint replacement, and after replacement but before run status publication. Compare final CPU parameters, optimizer, RNG draws, snapshot, episode IDs and scientific metric rows with uninterrupted output. Account for extra wall time separately.
- [ ] Run `python -m pytest -q tests/test_resume.py` and observe the missing record/CLI paths fail.
- [ ] Implement a unique run directory, single writer, temporary checkpoint plus same-filesystem atomic replace and a committed metric index. Recover a partial trailing JSONL line. Save run status, scientific hashes, lock, snapshots, RNG states, next batch, audit record references and accumulated costs. Log failed attempts separately. `episodes.jsonl` stores additive counts and draw IDs. Publish typed `audits.npz` per batch and expose it via the committed checkpoint. Generate a Markdown summary and CSV from records, including failed methods and pending measurements. Refuse accidental overwrite by a new run.
- [ ] Run the tests, then the following two commands. Expect two committed updates, finite losses, eight scored queries per smoke episode, a readable report and an audit-free inference measurement. Counts and regenerated scientific tables must agree after restart.

  ```bash
  python -m cml pilot --config configs/smoke.json --methods trace_pg --out artifacts/smoke
  python -m cml report --input artifacts/smoke --out artifacts/reports/smoke
  ```

- [ ] Commit the reproducible demonstrator. Its output qualifies as a functional run.

### Task 6 — Test whether there is anything worth learning

**Files** — Create `cml/baselines.py`, `cml/study.py`, `tests/test_headroom.py`. Extend the CLI, report and README with the first anchor run.

**Interfaces** — `run_headroom(cfg, out_dir, cap_seconds) -> HeadroomDecision`. `HeadroomDecision` carries the completed methods, fold means, measured resources, calibration hash, reason and `outcome` in `learning_pilot, auditor_only, stop, inconclusive`. Command `headroom --config PATH --out DIR [--cap-seconds N]`.

- [ ] Write `test_fold_isolation`, `test_rule_and_dictionary_limits`, `test_reference_calibration` and `test_headroom_stop`. Verify paid bytes never exceed budget, a miss predicts a uniform distribution, a low-quality report can be rejected, smoothed probabilities sum to one, and fold B labels cannot change a fit on fold A. Test the decision on known dominated, mixed-fold and incomplete inputs.
- [ ] Run `python -m pytest -q tests/test_headroom.py` and observe the missing baselines/study fail.
- [ ] Implement never/all/rate-matched random, cue/count/recency rule, LRU last-class and LRU decayed-count dictionaries. Use bounded typed arrays, count all index/slot metadata and give each method 18,432 mutable bytes at the anchor comparison. Tune smoothing, source weights, thresholds and decay on validation. Include the already implemented continuous full-BPTT gate. Use the specified shared `p=.5` calibration grid for matched estimators. Log all candidates, boundaries, costs and tie resolution. Keep native system tuning separate.
- [ ] Implement two-fold cross-fitting with 32 episodes per fold and a separate 32-episode validation bank. Fit weighted linear utility ridge with unpenalized intercept on the training half, selecting ridge from `1e-4,1e-2,1` on validation. Execute positive-utility decisions on the other fold, swap and compare paired downstream losses with the cue rule and factual reference. Fit/tune the ordinary learner without access to the scored fold. Log matched A/A, clean recall, the strict null and a reliability-dominated control with `rho=0`, all ticket delays log-uniform from 1–16 and the anchor's .75 source cue. Log oracle conditional regret, positive/negative/near-zero effects by action, signed tail and absolute effect mass beyond 64. Use dense all-anchor only on short tapes and sparse labels on full-length episodes.
- [ ] Run the tests and `python -m cml headroom --config configs/anchor.json --out artifacts/headroom --cap-seconds 7200`. Include three warmed, synchronized paired dense/compact blocks on a fixed anchor tape at `B=1,K=8` inside the cap. Record parity, time, spread and state bytes. Regenerate the report. Inspect both folds, ordinary baselines' validation curves, actual query ages and fallback prevalence. Apply the spec's spending rule. An omitted or unconverged mandatory comparator under the cap yields a bounded or inconclusive result. Save any diagnostic decision before running it.
- [ ] Commit the headroom experiment. On `stop` or `inconclusive`, retain the report and the unfinished questions as the PoC result. On `auditor_only`, run only the dense/trace profiling portion of Task 7 and report it.

### Task 7 — Determine what finite credit buys at equal cost

**Files** — Extend `cml/learn.py`, `cml/study.py`, `cml/environment.py`, `cml/report.py`, CLI. Create `tests/test_pilot.py`.

**Interfaces** — `paired_binary_grad(logits, uniforms, loss_plus, loss_minus, method) -> Tensor` for ARM/DisARM. `control_effects(records, kind, rng) -> (effects, provenance)`. Anchor `pilot --config PATH --headroom DIR --cap-seconds N --out DIR` loads the recorded decision and enforces its selected scope and allocated time.

- [ ] Write `test_antithetic_exact_mean`, `test_shuffled_and_constant_controls`, `test_cost_ledger` and `test_method_eligibility`. Integrate over intervals cut by `0,p,1-p,1` in a six-bit problem. Check exact ARM and DisARM mean against enumeration, including shared logits and nearly saturated policies. Assert a shuffle has no same-episode donors, preserves the target multiset and stays inside its snapshot. A constant replaces each label with its current training stratum's weighted mean.
- [ ] Run `python -m pytest -q tests/test_pilot.py` and observe the missing estimators/controls fail.
- [ ] Implement the two-tape estimators from [blueprint §6.2](../../blueprint.md#62-implementable-discrete-estimator-formulas) using detached loss differences, gradients through logits and a batch mean. Benchmark Trace-PG, Trace-Reg (MSE and Huber), derivative, ARM, DisARM, continuous BPTT and Task 6's controls. For shuffling use position and scored-query-count quartiles, merge adjacent count bins first and position bins second as needed, and retain the donor mapping. If a distinct-episode permutation remains impossible, flag that snapshot and withhold the attribution contrast until the effective batch design supports it. Compare genuine, shuffled, bin-mean and fixed-rate controls. Match `K`, horizon, initialization and reader for finite/derivative. Run `H=64` versus full and `K=1` versus 8 without pooling their differently scaled targets.
- [ ] Profile common-backend dense/compact parity at identical tapes, anchors and vectorized query scoring, including the affine projection. Start with `(T,d,K)=(128,32,1)` and `(512,64,8)`, then vary one of `K`, microbatch or reader at a time to locate a measured crossover. Separate cold cost, synchronized warm timing, tuning, fitting, validation and audit-free deployment. Start with five timed blocks after warmup, target a coefficient of variation at or below 5%, cap warmup at 20 blocks and flag unstable results. Randomize method order. Keep CPU thread count fixed. Show comparable CPU results and any independently validated faster device. Include peak process bytes and sampled driver bytes separately.
- [ ] Run the tests. Allocate `CML_PILOT_CAP_SECONDS` from the measured headroom costs and local time budget, then run `python -m cml pilot --config configs/anchor.json --headroom artifacts/headroom --cap-seconds "$CML_PILOT_CAP_SECONDS" --out artifacts/pilot`. Start the learning-rate search at `1e-4,3e-4,1e-3,3e-3` and give comparable validation and elapsed tuning budgets. Expand boundary optima or label the constrained comparison. Record data consumed, validation loss-versus-fitting and tuning-plus-fitting curves, gradient error per second, saturation and actual decision regret. Use an initial six independent paired replicates only when the time forecast supports them. An auditor-only decision produces parity and cost tables.
- [ ] Commit the learning/cost study and its provenance. Classify cheaper equivalent auditing, a finite-credit improvement, a stronger ordinary method and an unresolved budget separately.

### Task 8 — Conditional expansion for a system-level claim

**Files** — Only on this path create `cml/alternatives.py`, `tests/test_alternatives.py`. Extend baseline selection in `cml/study.py`.

**Interfaces** — Each ordinary alternative uses the same public event, pre-write prediction and released feedback interface as `score_episode`, and reports its own mutable bytes, static assets and validation search cost.

- [ ] Write tests for straight-through forward equality to a hard action, action-independent REINFORCE baselines, KDA/GDN2 tied-channel limits, RLS versus float64 batch ridge, deterministic FIFO/LRU/LFU ties and a larger memory using the same public inputs.
- [ ] Run `python -m pytest -q tests/test_alternatives.py` and observe the missing methods fail.
- [ ] Implement the selected comparison family's complete applicable set from blueprint §§6.1–6.5. This includes reward-to-go REINFORCE with trained baseline and two-sample leave-one-out, change persistence/residual surprise, KDA and GDN2 blocks, RLS and a larger ordinary memory. Train recurrence alternatives by their native rules. Charge covariance matrices, lookup state, larger projections and search. For larger state use a documented fixed feature lift of the same public key, then validate the capacity/latency tradeoff. Use independent scalar-loop or least-squares oracles. Pin and attribute any upstream code actually incorporated.
- [ ] Rerun the tests and the development pilot with the enlarged eligible set, fresh development records and the same budget rules. Record any failed implementation and narrow the claim if an applicable competitor is unavailable. Require this step before freezing a broad comparator.
- [ ] Commit this expansion independently so the core remains runnable without it.

### Task 9 — Decide if a protected comparison is affordable

**Files** — Extend `cml/study.py`, `cml/records.py`, the CLI and the tested lock for SciPy. Create `tests/test_design.py`.

**Interfaces** — `design_and_freeze(pilot_dir, out_dir, cap_seconds, *, plan_only=False) -> decision`. The command `freeze --pilot DIR --out DIR --cap-seconds N [--plan-only]` always writes `power_plan.json`. Plan-only mode records the design choices. A complete feasible design and finalized analysis code are prerequisites for publishing the confirmable manifest in Task 10.

- [ ] Write `test_select_validation_comparator`, `test_power_paths` and `test_protected_guard`. Make a CF-family member artificially best and verify it is ineligible. Test zero/negative pilot gap, missing strong method, unaffordable replication, duplicated seed namespaces and a changed config after freeze. Replace the protected data loader with an exception during design to prove it is never called.
- [ ] Run `python -m pytest -q tests/test_design.py` and observe the missing design contracts fail.
- [ ] Use validation episode means at one recorded equal-cost landmark to select the best eligible non-CF method, including cheap rules and dictionaries. Resolve exact ties by lower inference time then stable method ID. Freeze the comparator's native primary mode, Trace-PG's stochastic mode and all thresholds before protected access. Use paired pilot differences, an upper SD bound and measured costs. Under the t design use a one-sided 90% upper SD bound, half the positive pilot gap and a smaller-effect sensitivity, 80% target power, conservative family-size-adjusted alpha for planning and a finite-sample t refinement. Estimate draw error by repeated policy draws within episodes and freeze a count that makes its SE at most one quarter of the pilot between-replicate SE where estimable. For unstable or zero variance, seek development evidence or report affordable precision. Record assumptions, forecast, affordable alternatives and the externally set run cap.
- [ ] Run the tests. Set `CML_CONFIRM_CAP_SECONDS` to the local budget allocated after inspecting the pilot cost forecast, then run `python -m cml freeze --pilot artifacts/pilot --out artifacts/design --cap-seconds "$CML_CONFIRM_CAP_SECONDS" --plan-only`. Inspect the feasible or inconclusive result and verify identical inputs reproduce the same design choices. Define the manifest hash over canonical scientific content including generator and analysis revisions, lock, methods, source/dirty hashes, families, banks, replicate IDs, draws, workloads, budgets, exclusions, policy modes, horizon, contrasts and inference rules. Store timestamps, output directories and generated artifacts outside that digest. Exercise publication and drift rejection on mock development data.
- [ ] Commit the design/guard code. An infeasible design goes directly to the existing report command with its power plan.

### Task 10 — Run the frozen comparison and reproduce the verdict

**Files** — Extend `cml/study.py`, `cml/report.py`, the CLI and the root `README.md` with the verified reproduction commands. Create `tests/test_report.py`.

**Interfaces** — `confirm --manifest PATH --out DIR [--resume]` executes only the frozen rows. `report --input DIR --out DIR` reconstructs each table, figure and decision from committed records.

- [ ] Write `test_nested_weights_and_aa`, `test_holm_family`, `test_frozen_shift` and `test_report_failures`. Episode A has one query and two draw loss sums of 0 and 2. B has nine queries and one draw loss sum of 27. Assert the replicate mean is 2. Duplicating all draws preserves replicate count and primary intervals. An exactly identical A/A comparison yields zero difference and p=1. A failed/missing replicate must be visible. Raw p-values `[.01,.60,.03]` must give Holm values `[.03,.60,.06]` in input order.
- [ ] Run `python -m pytest -q tests/test_report.py` and observe the missing protected/report paths fail.
- [ ] Implement the fixed comparison and analysis. Train independently per outer replicate, pair exogenous banks across methods, use each learned policy's own actions, then apply identical checkpoints to IID and long delay. Compute one paired difference per replicate, paired mean/t interval, whole-replicate bootstrap sensitivity and Holm-adjusted two-sided tests at .05. A positive conclusion requires the prespecified direction. Report genuine-versus-shuffled on IID and add finite-versus-derivative to the family only if frozen. Label loss by deployment mode, data, time, state bytes, failures and slices. Freeze before any new protected access following a scientific amendment.
- [ ] Run `python -m pytest -q`. Run a clean-environment installation from the lock, repeat the Task 5 smoke workflow, the forced-recovery test and a miniature **development-only** end-to-end manifest fixture. Commit the verified execution/analysis code and README before publishing the real manifest.
- [ ] For a feasible design, finalize the manifest against that revision. Verify its design choices match the recorded power plan. Run the fixed rows and regenerate the report with the following commands. Expect exactly the declared replicate/method/condition rows or a recorded incomplete result. A repeated report must regenerate the same scientific tables.

  ```bash
  python -m cml freeze --pilot artifacts/pilot --out artifacts/preregistration --cap-seconds "$CML_CONFIRM_CAP_SECONDS"
  python -m cml confirm --manifest artifacts/preregistration/manifest.json --out artifacts/confirmation
  python -m cml report --input artifacts/confirmation --out artifacts/reports/confirmation
  ```

- [ ] Record the verdict against the frozen manifest. A correctness defect, no observed headroom, a cheaper auditor, a competitive alternative, a cost tradeoff, a restricted learning advantage and an inconclusive estimate each have a distinct interpretation.

## Follow-on decisions

The local plan ends with the applicable result above. Stage B earns its own short plan when fixed-representation evidence identifies a representation question. That plan must test simultaneous snapshot gradients before either optimizer step, charge replay and repeat attribution with fresh replicates. Adaptive branching, continuous aliases and teacher-forced text each have different scientific and data prerequisites in the [specification's extension table](../specs/2026-12-02-trace-cf-poc-design.md#where-the-rest-of-the-blueprint-goes). Select the one that addresses the observed limitation.
