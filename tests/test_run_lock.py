import fcntl

import pytest

from cml.config import load_config
from cml.records import run_smoke


def test_second_writer_cannot_resume_same_run(tmp_path):
    cfg = load_config("configs/smoke.json")
    path = tmp_path/"run"
    run_smoke(cfg,path)
    original = (path/"episodes.jsonl").read_bytes()
    with (path/".writer.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError,match="writer"):
            run_smoke(cfg,path,resume=True)
    assert (path/"episodes.jsonl").read_bytes() == original
