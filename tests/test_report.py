import json

import pytest

from cml.records import render_report


def test_headroom_report_rejects_missing_completed_episode_ledger(tmp_path):
    study = tmp_path/"headroom"
    study.mkdir()
    manifest = {"type":"headroom","status":"complete","title":"# Fixed study","summary":["Cached result"],
                "bank_size":2,"rows":[{"method":"fixed_p05","fold":"a","mode":"stochastic",
                                       "fit_seconds":0.,"state_bytes":16}]}
    (study/"run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="episode ledger"):
        render_report(study,tmp_path/"report")
