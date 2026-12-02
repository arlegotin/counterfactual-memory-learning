from dataclasses import replace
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
    modified = replace(ep, labels={i:(y+1)%cfg.C for i,y in ep.labels.items()},
                       private={i:{"extra": 1-a.get("truth",0)} for i,a in ep.private.items()})
    other = compile_episode(modified,cfg)
    torch.testing.assert_close(tape.features,other.features,atol=0,rtol=0)
    uniforms = np.random.default_rng(42).random(cfg.T)
    torch.testing.assert_close(gate_actions(state,tape,"fractional",uniforms),
                               gate_actions(state,other,"fractional",uniforms),atol=0,rtol=0)
    actions=gate_actions(state,tape,"stochastic",uniforms,force={0:1})
    flipped=gate_actions(state,other,"stochastic",uniforms,force={0:0})
    torch.testing.assert_close(actions[1:],flipped[1:])
