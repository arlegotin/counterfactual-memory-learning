from itertools import product

import numpy as np
import torch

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
