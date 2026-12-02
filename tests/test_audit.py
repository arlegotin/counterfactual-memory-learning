from dataclasses import replace
import numpy as np
import pytest
import torch

from cml.audit import audit_episode, compile_episode, numpy_oracle, select_anchors
from cml.config import load_config
from cml.stream import Episode, PublicEvent, make_episode


def simple(cfg, target=0):
    key = np.eye(1, cfg.dk)[0]
    return Episode((PublicEvent(0,"observation",key,0,0,1,1),
                    PublicEvent(1,"query",key,0)), {1:target}, {}, 0, 0)


@pytest.mark.parametrize("fact", [0,1])
@pytest.mark.parametrize("label,effect", [(0,.3798854930),(1,-.6201145070)])
def test_signs_and_denominators(fact,label,effect):
    cfg = replace(load_config("configs/smoke.json"), C=2, temperature=1, beta=1, lam=1)
    tape = compile_episode(simple(cfg,label),cfg,dtype=torch.float64)
    results = audit_episode(tape,[fact,0],[0],pi=1,cfg=cfg,engine="trace",
                            target_kind="episode_Q",snapshot_id=0)
    assert results[0].effect == pytest.approx(effect,abs=1e-10)
    window = audit_episode(tape,[fact,0],[0],pi=1,cfg=cfg,engine="trace",
                           target_kind="window_H",H=64,snapshot_id=0)[0]
    assert window.effect == pytest.approx(effect/64,abs=1e-11)
    assert window.right_censored and window.n_scored == 1


@pytest.mark.parametrize("dtype,tol", [(torch.float64,1e-10),(torch.float32,1e-4)])
def test_dense_trace_and_independent_oracle(dtype,tol):
    cfg = load_config("configs/smoke.json")
    ep = make_episode(cfg,split="development",replicate=0,bank="oracle",episode_id=1)
    tape = compile_episode(ep,cfg,dtype=dtype)
    acts = np.random.default_rng(42).integers(2,size=cfg.T)
    anchors = [0,1,2,ep.candidates[-1]]
    want = [numpy_oracle(ep,cfg,acts,t) for t in anchors]
    for engine in ("trace","dense"):
        results = audit_episode(tape,acts,anchors,pi=.3,cfg=cfg,engine=engine,
                                target_kind="episode_Q",snapshot_id=4)
        np.testing.assert_allclose([r.effect for r in results],want,atol=tol,rtol=tol)


def test_sampling_is_unique_and_handles_no_candidates():
    rng = np.random.default_rng(2)
    anchors, pi = select_anchors([0,2,7,9],2,rng)
    assert len(set(anchors)) == 2 and set(anchors) <= {0,2,7,9} and pi == .5
    assert select_anchors([],2,rng) == ([],None)
