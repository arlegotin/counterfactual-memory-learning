from dataclasses import fields
import numpy as np
import pytest

from cml.config import load_config
from cml.stream import PublicEvent, RawHistory, make_episode, demonstration


@pytest.mark.parametrize("preset,queries,candidates,width", [("smoke",8,56,17),("anchor",120,392,101)])
def test_stream_and_public_history(preset, queries, candidates, width):
    cfg = load_config(f"configs/{preset}.json")
    ep = make_episode(cfg, split="development", replicate=0, bank="a", episode_id=0)
    assert (ep.Q, len(ep.candidates)) == (queries, candidates)
    assert all(event.kind == "observation" for event in ep.events[:32])
    assert all(sum(e.kind == "query" for e in ep.events[i:i+4]) == 1 for i in range(32, cfg.T, 4))
    assert {field.name for field in fields(PublicEvent)} == {
        "index", "kind", "key", "key_id", "reported_class", "source_cue", "relevance_cue"}
    event = ep.events[0]
    history = RawHistory(cfg)
    assert history.features(event).shape == (width,)
    assert history.features(event)[-3:].tolist() == [0, 1, 0]
    history.observe(event)  # Whether the gate accepts is irrelevant.
    assert history.features(event)[-3] > 0
    before = history.count.copy()
    history.observe(next(event for event in ep.events if event.kind == "query"))
    np.testing.assert_array_equal(history.count, before)
    assert ep.digest == make_episode(cfg, split="development", replicate=0, bank="a", episode_id=0).digest
    assert ep.family != make_episode(cfg, split="validation", replicate=0, bank="a", episode_id=0).family


def test_control_tape():
    cfg = load_config("configs/smoke.json")
    ep = demonstration(cfg, "clean")
    assert ep.Q == cfg.C and len(ep.candidates) == cfg.C
    for event in ep.events:
        assert np.linalg.norm(event.key) == 1
