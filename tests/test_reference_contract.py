from dataclasses import replace
from itertools import combinations, product
from math import exp, log1p, prod

import numpy as np
import pytest
import torch

from cml.audit import audit_episode, compile_episode
from cml.config import load_config
from cml.learn import gate_loss
from cml.stream import Episode, PublicEvent


def test_sparse_shared_parameter_gradient_matches_enumeration():
    episodes = [
        ([(0, 1, 1), (1, -.5, -1), (3, .25, 1)], [(2, 1), (4, 0)]),
        ([(0, -1, -1), (2, .75, 1), (3, -.25, 1), (5, .5, -1)], [(1, 0), (4, 1), (6, 0)]),
    ]
    weights = torch.tensor([.18, -.34], dtype=torch.float64, requires_grad=True)
    total = weights.new_zeros(())
    mean_loss = 0.
    for observations, queries in episodes:
        n = len(observations)
        x = weights.new_tensor([x for _,x,_ in observations])
        probabilities = (weights[0]+weights[1]*x).sigmoid()
        outcomes = {}
        for actions in product((0,1), repeat=n):
            updates = {t:(v,action) for (t,_,v),action in zip(observations,actions)}
            truth = dict(queries)
            memory = 0.
            loss = 0.
            for t in range(max(truth)+1):
                if t in truth:
                    loss += log1p(exp(memory if truth[t] else -memory))
                memory *= .97
                if t in updates:
                    value,action = updates[t]
                    memory += action*.7*(value-memory)
            outcomes[actions] = loss/len(queries)
        anchors = list(combinations(range(n),2))
        for actions,factual_loss in outcomes.items():
            mass = prod(p if a else 1-p for p,a in zip(probabilities.detach().tolist(),actions))
            mean_loss += mass*factual_loss/len(episodes)
            for pair in anchors:
                effects = []
                for i in pair:
                    reject, accept = [actions[:i]+(a,)+actions[i+1:] for a in (0,1)]
                    effects.append(outcomes[reject]-outcomes[accept])
                loss = gate_loss(probabilities[list(pair)], weights.new_tensor(effects),
                                 weights.new_full((2,),2/n), B=len(episodes))
                total += mass*loss/len(anchors)
    (gradient,) = torch.autograd.grad(total,weights)
    assert mean_loss == pytest.approx(.758740650525, abs=1e-11)
    torch.testing.assert_close(gradient,weights.new_tensor([.016852993446,.004438869631]),
                               atol=1e-9,rtol=0.)


@pytest.mark.parametrize("engine",["trace","dense","derivative"])
def test_empty_feedback_and_no_future_query(engine):
    cfg = replace(load_config("configs/smoke.json"), C=2)
    key = np.eye(1,cfg.dk)[0]
    episode = Episode((PublicEvent(0,"observation",key,0,1,1,1),),{},{},0,0)
    tape = compile_episode(episode,cfg)
    result = audit_episode(tape,[0],[0],pi=1.,cfg=cfg,engine=engine,target_kind="episode_Q",
                           snapshot_id=3)
    assert result[0].effect == 0 and result[0].n_scored == 0 and result[0].snapshot_id == 3
