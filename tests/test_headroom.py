from dataclasses import replace
import numpy as np

from cml.baselines import Dictionary
from cml.config import load_config
from cml.study import spending_decision


def test_dictionary_respects_budget_and_evicts():
    cfg = replace(load_config("configs/smoke.json"),Nkeys=8)
    d = Dictionary(cfg,"last",budget=64,smoothing=.02,decay=1.,admission="all",weight=1.)
    assert d.nbytes <= 64
    assert np.allclose(d.predict(0,0), .25)
    d.observe(0,0,1,1)
    d.observe(1,1,1,2)
    d.observe(2,2,1,3)
    assert np.allclose(d.predict(0,4), .25)
    assert d.predict(2,4).argmax() == 2
    assert np.isclose(d.predict(2,5).sum(),1)


def test_decision_requires_both_folds_and_rejects_dominance():
    assert spending_decision([.01,.02],dominated=False,complete=True,audit_question=False) == "learning_pilot"
    assert spending_decision([.01,0],dominated=False,complete=True,audit_question=False) == "stop"
    assert spending_decision([.01,.02],dominated=True,complete=True,audit_question=False) == "stop"
    assert spending_decision([.01,.02],dominated=True,complete=True,audit_question=True) == "auditor_only"
    assert spending_decision([],dominated=False,complete=False,audit_question=False) == "inconclusive"
