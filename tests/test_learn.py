import numpy as np
import pytest
import torch

from cml.audit import compile_episode
from cml.config import load_config
from cml.learn import gate_loss
from cml.stream import make_episode
from cml.train import fit_batch, new_state, score_episode, gate_actions


def test_gate_gradient_sign_and_scale():
    logits = torch.zeros(2,dtype=torch.float64,requires_grad=True)
    total = gate_loss(logits.sigmoid(), logits.new_tensor([.4,-.2]),
                      logits.new_tensor([.5,1.]), B=2)
    gradient, = torch.autograd.grad(total,logits)
    torch.testing.assert_close(gradient, logits.new_tensor([-.1,.025]))


def test_dense_compact_updates_and_audit_free_evaluation():
    cfg = load_config("configs/smoke.json")
    tapes = [compile_episode(make_episode(cfg,split="development",replicate=0,
                                         bank="learn",episode_id=i),cfg) for i in range(2)]
    a = new_state(cfg,replicate=0)
    b = new_state(cfg,replicate=0)
    fit_batch(a,tapes,cfg,method="trace_pg",microbatch=1)
    fit_batch(b,tapes,cfg,method="dense_cf",microbatch=2)
    for left,right in zip(a.gate.parameters(),b.gate.parameters()):
        torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-5)
    assert a.snapshot == b.snapshot == 1
    score = score_episode(a,tapes[0],method="trace_pg",mode="stochastic",
                          uniforms=np.full(cfg.T,.4))
    assert score["query_count"] == 8 and score["loss_sum_nats"] > 0
    assert a.snapshot == 1


def test_private_feedback_cannot_change_later_gate_actions():
    cfg=load_config("configs/smoke.json")
    ep=make_episode(cfg,split="development",replicate=0,bank="leak",episode_id=0)
    tape=compile_episode(ep,cfg)
    state=new_state(cfg,replicate=0)
    tape.targets[:] = (tape.targets + 1) % cfg.C
    actions=gate_actions(state,tape,"stochastic",np.full(cfg.T,.5),force={0:1})
    flipped=gate_actions(state,tape,"stochastic",np.full(cfg.T,.5),force={0:0})
    torch.testing.assert_close(actions[1:],flipped[1:])
