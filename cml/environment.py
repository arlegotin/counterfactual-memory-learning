import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from .memory import delta_step, read


def _exercise(device, dtype):
    rng = torch.Generator().manual_seed(7)
    keys = F.normalize(torch.randn(12, 2, 5, generator=rng, dtype=torch.float64), dim=-1)
    keys = keys.to(device=device, dtype=dtype)
    values = torch.randn(12, 2, 3, generator=rng, dtype=torch.float64).to(device=device, dtype=dtype)
    layer = torch.nn.Linear(5, 1, device=device, dtype=dtype)
    with torch.no_grad():
        layer.weight.fill_(.25)
        layer.bias.fill_(.1)
    optimizer = torch.optim.Adam(layer.parameters(), lr=.001)
    matrix = torch.zeros(2, 3, 5, device=device, dtype=dtype)
    outputs = []
    for index, (keys_at, values_at) in enumerate(zip(keys, values)):
        outputs.append(read(matrix, keys_at))
        action = layer(keys_at).tanh().sigmoid().squeeze(-1)
        valid = torch.tensor([True, index < 11], device=device)
        matrix = delta_step(matrix, keys_at, values_at, action, .97, .5, valid=valid)
    logits = torch.stack(outputs)
    loss = F.cross_entropy(logits.reshape(-1, 3), torch.arange(24, device=device) % 3)
    loss.backward()
    gradients = torch.cat([p.grad.flatten() for p in layer.parameters()]).detach()
    optimizer.step()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "probe.pt"
        torch.save({"layer": layer.state_dict(), "optimizer": optimizer.state_dict()}, path)
        restored = torch.load(path, map_location=device, weights_only=True)
        for key, value in layer.state_dict().items():
            torch.testing.assert_close(value, restored["layer"][key], rtol=0, atol=0)
    if device == "mps":
        torch.mps.synchronize()
    return torch.cat([matrix.flatten(), logits.detach().flatten(),
                      loss.detach().reshape(1), gradients]).detach().cpu().double()


def _ram():
    result = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
    if result.returncode == 0:
        return int(result.stdout)
    return None


def probe(out):
    torch.set_num_threads(1)
    reference = _exercise("cpu", torch.float64)
    results = {}
    for device, dtype in (("cpu", torch.float32), ("mps", torch.float32)):
        if device == "mps" and (not torch.backends.mps.is_available()
                                or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"):
            results[device] = {"status": "unavailable or implicit fallback enabled"}
            continue
        try:
            actual = _exercise(device, dtype)
            error = float(torch.linalg.vector_norm(actual - reference)
                          / max(1., float(torch.linalg.vector_norm(reference))))
            grad_cos = float(F.cosine_similarity(actual[-6:], reference[-6:], dim=0))
            results[device] = {"status": "pass" if error <= 1e-4 and grad_cos >= .9999 else "fail",
                               "normalized_error": error, "gradient_cosine": grad_cos}
        except (RuntimeError, ValueError, AssertionError, NotImplementedError) as error:
            results[device] = {"status": "fail", "error": str(error)}
    disk = shutil.disk_usage(".")
    report = {"platform": platform.platform(), "architecture": platform.machine(),
              "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
              "ram_bytes": _ram(), "free_disk_bytes": disk.free, "threads": torch.get_num_threads(),
              "cpu_float64": "pass", "float32": results,
              "reference_backend": "cpu"}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(report, indent=2) + "\n")
    if results["cpu"]["status"] != "pass":
        raise RuntimeError("CPU float32 parity failed")
    return report
