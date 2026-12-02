from cml.environment import probe


def test_same_inputs_across_precisions(tmp_path):
    result = probe(tmp_path)
    assert result["float32"]["cpu"]["normalized_error"] < 1e-4
