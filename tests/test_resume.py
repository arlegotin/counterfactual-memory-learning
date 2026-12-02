from dataclasses import replace
import json

import pytest
import torch

from cml.config import load_config
from cml.records import run_smoke, render_report


@pytest.mark.parametrize("stage",["before_checkpoint","after_checkpoint"])
def test_resume_discards_only_uncommitted_work(tmp_path,stage):
    cfg = load_config("configs/smoke.json")
    full, resumed = tmp_path/"full", tmp_path/"resumed"
    run_smoke(cfg,full)
    with pytest.raises(InterruptedError):
        run_smoke(cfg,resumed,interrupt=(0,stage))
    with pytest.raises(ValueError,match="config"):
        run_smoke(replace(cfg,updates=3),resumed,resume=True)
    run_smoke(cfg,resumed,resume=True)
    a = torch.load(full/"checkpoint.pt",weights_only=True)
    b = torch.load(resumed/"checkpoint.pt",weights_only=True)
    assert a["next_batch"] == b["next_batch"] == 2
    for name in a["gate"]:
        torch.testing.assert_close(a["gate"][name],b["gate"][name],rtol=0,atol=0)
    assert (full/"episodes.jsonl").read_bytes() == (resumed/"episodes.jsonl").read_bytes()
    assert len((resumed/"episodes.jsonl").read_text().splitlines()) == 12
    manifest = json.loads((resumed/"run.json").read_text())
    assert manifest["status"] == "complete" and manifest["failed_attempts"]
    report = render_report(resumed,tmp_path/"report")
    assert "Smoke" in report.read_text()
