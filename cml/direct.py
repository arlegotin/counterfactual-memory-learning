"""Paired, full-length comparison of memory-write learning rules."""
from bisect import bisect_right
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from itertools import product
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .audit import compile_episode
from .baselines import dictionary_episode
from .config import Config
from .records import append_rows, source_digest, write_json
from .stream import make_episode
from .train import fit_batch, gate_actions, new_state, query_reads, reference_actions


PROTOCOL = Config(master_seed=314159, B=8, updates=48, lam=1., beta=.5,
                  temperature=16., learning_rate=.003)
METHODS = ("trace_pg", "derivative_trace", "disarm", "continuous_bptt")
CONTROLS = ("always_write", "dict_counts", "fixed_p05", "trace_fractional", "trace_permuted")
CONDITIONS = ("iid", "long_delay")
COUNTS = dict(smoothing=.005, decay=.85, admission="all", weight=3.)


def budget_indices(times):
    budget = min(clock[-1] for clock in times.values())
    return budget, {name: bisect_right(clock, budget) - 1 for name, clock in times.items()}


def permute_writes(actions, writes, uniforms):
    mixed = actions.copy()
    indices = np.asarray(writes, dtype=int)
    mixed[indices] = actions[indices[np.argsort(uniforms[indices])]]
    return mixed


def _tape(cfg, role, rep, identity, condition="iid"):
    return compile_episode(make_episode(cfg, split="direct_" + role, bank="stream",
                                        replicate=rep, episode_id=identity, condition=condition), cfg)


def _fit(cfg, rep):
    order = METHODS[rep % len(METHODS):] + METHODS[:rep % len(METHODS)]
    states = {name: new_state(cfg, replicate=rep) for name in order}
    times = {name: [0.] for name in order}
    weights = {name: [deepcopy(state.gate.state_dict())] for name, state in states.items()}
    for update in range(cfg.updates):
        tapes = [_tape(cfg, "train", rep, update * cfg.B + n) for n in range(cfg.B)]
        for name, state in states.items():
            result = fit_batch(state, tapes, cfg, method=name, microbatch=cfg.B)
            times[name].append(times[name][-1] + result["fit_seconds"])
            weights[name].append(deepcopy(state.gate.state_dict()))
    budget, matched = budget_indices(times)
    selected = {}
    for name in order:
        for index in {matched[name], cfg.updates}:
            gate = new_state(cfg, replicate=rep)
            gate.gate.load_state_dict(weights[name][index])
            selected[name, index] = gate
    return selected, dict(replicate=rep, order=order, cumulative_fit_seconds=times,
                          matched_seconds=budget, matched_updates=matched,
                          train_family=tapes[0].episode.family)


def _scores(tape, cfg, actions):
    reads, labels = query_reads(tape, cfg, actions)
    logits = cfg.temperature * reads
    loss = np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(labels)), labels]
    return (loss.mean(dtype=np.float64), (logits.argmax(axis=1) == labels).mean(),
            actions[list(tape.writes)].mean(dtype=np.float64))


def _observations(cfg, tape, models, fit, draws, condition):
    final = cfg.updates
    reference = models["trace_pg", final]
    uniforms = [reference_actions(reference, tape, f"direct_eval_draw_{d}") for d in range(draws)]
    scores = {}
    for (name, index), state in models.items():
        if name == "continuous_bptt":
            actions = gate_actions(state, tape, "fractional", None).numpy()
            scores[name, index] = [_scores(tape, cfg, actions)]
            continue
        binary = [gate_actions(state, tape, "stochastic", u).numpy() for u in uniforms]
        scores[name, index] = [_scores(tape, cfg, a) for a in binary]
        if name == "trace_pg" and index == final:
            permuted = [permute_writes(a, tape.writes, reference_actions(
                reference, tape, f"direct_permute_{d}")) for d, a in enumerate(binary)]
            scores["trace_permuted", final] = [_scores(tape, cfg, a) for a in permuted]
            fractional = gate_actions(state, tape, "fractional", None).numpy()
            scores["trace_fractional", final] = [_scores(tape, cfg, fractional)]
    scores["always_write", final] = [_scores(tape, cfg, np.ones(cfg.T, dtype=bool))]
    scores["fixed_p05", final] = [_scores(tape, cfg, u < .5) for u in uniforms]
    budget = 4 * cfg.dk * cfg.dv + 8 * cfg.Nkeys
    counts = dictionary_episode(tape, cfg, "counts", COUNTS, budget)
    scores["dict_counts", final] = [(counts["loss_sum_nats"] / counts["query_count"],
                                     counts["correct_count"] / counts["query_count"],
                                     counts["accepted_writes"] / counts["candidates"])]
    rows = []
    for budget_name, names in (("updates", METHODS + CONTROLS), ("fit_time", METHODS)):
        for name in names:
            index = final if budget_name == "updates" else fit["matched_updates"][name]
            samples = scores[name, index]
            loss, accuracy, strength = np.mean(samples, axis=0)
            rows.append(dict(replicate=fit["replicate"], family=tape.episode.family,
                             episode=tape.episode.episode_id, condition=condition, budget=budget_name,
                             method=name, update=index if name in METHODS or name.startswith("trace_") else None,
                             draws=len(samples), queries=tape.episode.Q, nll=loss,
                             accuracy=accuracy, write_strength=strength))
    return rows


def summarize(run, rows):
    reps = range(run["replicates"])
    conditions = CONDITIONS
    budgets = {"updates": METHODS + CONTROLS, "fit_time": METHODS}
    episodes = range(run["eval_episodes"])
    expected = {(c, b, m, r, e) for c in conditions for b, methods in budgets.items()
                for m, r, e in product(methods, reps, episodes)}
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("condition", "budget", "method", "replicate", "episode"))
        if key not in expected:
            raise ValueError("unexpected or repeated observation in episode ledger")
        expected.remove(key)
        grouped[key[:-1]].append([row["nll"], row["accuracy"], row["write_strength"]])
    if expected:
        raise ValueError("incomplete episode ledger")
    means = {k: np.mean(values, axis=0) for k, values in grouped.items()}
    table = []
    passed = True
    for c in conditions:
        for b, methods in budgets.items():
            for m in methods:
                values = np.stack([means[c, b, m, r] for r in reps])
                diffs = values[:, 0] - [means[c, b, "trace_pg", r][0] for r in reps]
                loss, accuracy, strength = values.mean(axis=0)
                table.append(dict(condition=c, budget=b, method=m, nll=loss, accuracy=accuracy,
                                  write_strength=strength, paired_gains=diffs.tolist()))
                if m in ("derivative_trace", "disarm", "continuous_bptt",
                         "always_write", "dict_counts", "trace_permuted"):
                    if b == "updates":
                        passed &= diffs.mean() >= .02 and np.count_nonzero(diffs > 0) >= 5
                    else:
                        passed &= diffs.mean() > 0
    standard = (run["config"] == asdict(PROTOCOL) and len(reps) == 6 and
                run["eval_episodes"] == 16 and run["eval_draws"] == 4)
    return dict(rows=table, fund_larger_study=bool(standard and passed))


def run_direct(out, *, cfg=PROTOCOL, replicates=6, episodes=16, draws=4):
    if min(replicates, episodes, draws) < 1:
        raise ValueError("positive replicate, episode and draw counts required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = perf_counter()
    run = dict(type="direct", schema_version=1, config=asdict(cfg), replicates=replicates,
               eval_episodes=episodes, eval_draws=draws, fits=[], source_digest=source_digest(),
               platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
               torch=str(torch.__version__), torch_threads=torch.get_num_threads())
    frozen = []
    for rep in range(replicates):
        models, fit = _fit(cfg, rep)
        frozen.append(models)
        run["fits"].append(fit)
    rows = []
    for rep, models in enumerate(frozen):
        fit = run["fits"][rep]
        for c, e in product(CONDITIONS, range(episodes)):
            tape = _tape(cfg, "eval", rep, e, c)
            fit["eval_family"] = tape.episode.family
            batch = _observations(cfg, tape, models, fit, draws, c)
            append_rows(out / "episodes.jsonl", batch)
            rows.extend(batch)
    summary = summarize(run, rows)
    write_json(out / "summary.json", summary)
    run.update(status="complete", elapsed_seconds=perf_counter() - start)
    write_json(out / "run.json", run)
    return run
