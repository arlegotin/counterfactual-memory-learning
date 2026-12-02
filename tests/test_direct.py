from itertools import product
import json
from dataclasses import asdict

import numpy as np
import torch
import pytest

from cml.audit import compile_episode
from cml.config import load_config
from cml.stream import make_episode
from cml.train import disarm_loss, fit_batch, new_state, predict_rollout, query_reads


def test_disarm_integrates_to_exact_gradient():
    logits = torch.tensor([1.2, -.8, 0.], dtype=torch.float64, requires_grad=True)
    probs = logits.sigmoid()
    table = np.array([3., 1., 6., 4., -2., 3., 0., 8.]).reshape(2, 2, 2)

    def score(bits):
        return table[tuple(bits.astype(int))]

    exact = sum(score(np.array(bits)) * torch.where(torch.tensor(bits).bool(), probs, 1-probs).prod()
                for bits in product(range(2), repeat=3))
    intervals = []
    for p in probs.detach().numpy():
        bounds = sorted({0., p, 1-p, 1.})
        intervals.append([((a+b)/2, b-a) for a, b in zip(bounds, bounds[1:])])
    integrated = 0.
    for box in product(*intervals):
        points, widths = np.array(box).T
        integrated += np.prod(widths) * disarm_loss(logits, points, score)
    torch.testing.assert_close(torch.autograd.grad(integrated, logits)[0],
                               torch.autograd.grad(exact, logits)[0], rtol=0, atol=1e-12)


def test_disarm_update_and_rollout_match_reference():
    cfg = load_config("configs/smoke.json")
    tapes = [compile_episode(make_episode(cfg, split="test", replicate=0, bank="fit",
                                         episode_id=i), cfg) for i in range(2)]
    actions = np.random.default_rng(42).random(cfg.T).astype(np.float32)
    reads, labels = query_reads(tapes[0], cfg, actions)
    logits = cfg.temperature * reads
    expected = predict_rollout(tapes[0], cfg, actions)["loss_sum_nats"]
    np.testing.assert_allclose((np.logaddexp.reduce(logits, axis=1)
                                - logits[np.arange(len(labels)), labels]).sum(), expected)
    left, right = (new_state(cfg, replicate=0) for _ in range(2))
    before = [p.detach().clone() for p in left.gate.parameters()]
    for state, microbatch in ((left, 1), (right, 2)):
        fit_batch(state, tapes, cfg, method="disarm", microbatch=microbatch)
    assert any(not torch.equal(p, q) for p, q in zip(before, left.gate.parameters()))
    for p, q in zip(left.gate.parameters(), right.gate.parameters()):
        torch.testing.assert_close(p, q)


def test_fit_budget_and_exact_write_count():
    from cml.direct import budget_indices, permute_writes

    budget, indices = budget_indices({"a": [0., 1., 2.], "b": [0., 2., 4.], "c": [0., 3., 5.]})
    assert budget == 2. and indices == {"a": 2, "b": 1, "c": 0}
    actions = np.array([1, 0, 0, 0, 1, 1], dtype=bool)
    mixed = permute_writes(actions, [0, 2, 4], np.array([.3, .2, .1, .5, .7, .4]))
    assert mixed.sum() == actions.sum() and not np.array_equal(mixed, actions)
    np.testing.assert_array_equal(mixed[[1, 3, 5]], actions[[1, 3, 5]])


def test_paired_study_and_rebuilt_report(tmp_path):
    from cml.direct import METHODS, run_direct, summarize
    from cml.records import render_report

    cfg = load_config("configs/smoke.json")
    out = tmp_path / "direct"
    run = run_direct(out, cfg=cfg, replicates=2, episodes=2, draws=2)
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    summary = summarize(run, rows)
    assert len(summary["rows"]) == 2 * (9 + len(METHODS))
    assert all(len(r["paired_gains"]) == 2 for r in summary["rows"])
    assert not summary["fund_larger_study"]
    for r in run["fits"]:
        assert r["train_family"] != r["eval_family"]
        assert set(r["matched_updates"]) == set(METHODS)
    for rep in range(2):
        subset = [r for r in rows if r["replicate"] == rep]
        assert len({r["family"] for r in subset}) == 1
        assert {r["condition"] for r in subset} == {"iid", "long_delay"}
    assert render_report(out, tmp_path / "report").exists()
    with pytest.raises(ValueError, match="episode ledger"):
        summarize(run, rows[1:])
    with pytest.raises(ValueError, match="episode ledger"):
        summarize(run, rows + rows[:1])


def test_funding_rule_uses_paired_runs_and_both_budgets():
    from cml.direct import CONDITIONS, CONTROLS, METHODS, PROTOCOL, summarize

    run = dict(config=asdict(PROTOCOL), replicates=6, eval_episodes=16, eval_draws=4)
    rows = []
    for c, rep, ep in product(CONDITIONS, range(6), range(16)):
        for budget, names in (("updates", METHODS + CONTROLS), ("fit_time", METHODS)):
            for name in names:
                # Large shared episode and run differences must cancel within a pair.
                loss = 1. + rep + ep + (.03 if name != "trace_pg" else 0.)
                rows.append(dict(condition=c, replicate=rep, episode=ep, budget=budget,
                                 method=name, accuracy=0., write_strength=.5, nll=loss))
    assert summarize(run, rows)["fund_larger_study"]
    subset = [r for r in rows if r["condition"] == "long_delay" and r["method"] == "disarm"]
    for row in subset:
        if row["budget"] == "fit_time":
            row["nll"] -= .04
    assert not summarize(run, rows)["fund_larger_study"]
    for row in subset:
        if row["budget"] == "fit_time":
            row["nll"] += .04
        elif row["replicate"] >= 4:
            row["nll"] -= .031
        else:
            row["nll"] += .05
    assert not summarize(run, rows)["fund_larger_study"]
