from dataclasses import asdict
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from uuid import uuid4

import numpy as np
import torch

from .audit import compile_episode
from .stream import make_episode
from .train import calibrate_regression, fit_batch, new_state, reference_actions, score_episode


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_digest():
    root = Path(__file__).parent
    files = sorted(root.glob("*.py"))
    lock = root.parent / "requirements.lock.txt"
    if lock.is_file():
        files.append(lock)
    return digest([(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])


def atomic_write(path, write):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda handle: handle.write(
        (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()))


def append_rows(path, rows):
    with path.open("ab") as handle:
        for row in rows:
            handle.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
        handle.flush()
        os.fsync(handle.fileno())


def save_batch(run_dir, state, metric_index, budget, *, next_batch, audits):
    payload = {"gate":state.gate.state_dict(), "optimizer":state.optimizer.state_dict(),
               "next_batch":next_batch, "snapshot":state.snapshot, "metric_index":metric_index,
               "budget":budget, "torch_rng":torch.get_rng_state(),
               "audits":audits,
               "regression":[state.mean,state.scale,state.regression_temperature]}
    atomic_write(run_dir/"checkpoint.pt",lambda file: torch.save(payload,file))


def _trim_metrics(path, index):
    with path.open("a+b") as handle:
        handle.seek(0)
        for _ in range(index):
            row = handle.readline()
            if not row.endswith(b"\n"):
                raise ValueError("checkpoint references missing metric records")
            json.loads(row)
        handle.truncate(handle.tell())
        handle.flush()
        os.fsync(handle.fileno())


def _tapes(cfg, *, split, bank, ids):
    return [compile_episode(make_episode(cfg,split=split,replicate=0,bank=bank,episode_id=i),cfg)
            for i in ids]


def _save_audits(path, records):
    if not records:
        return
    metadata = [asdict(r) for r in records]
    features = np.stack([r.pop("h").numpy() for r in metadata])
    atomic_write(path, lambda handle: np.savez_compressed(
        handle, features=features, metadata=np.asarray([json.dumps(r) for r in metadata])))


def run_smoke(cfg, out, *, method="trace_pg", resume=False, interrupt=None):
    out = Path(out)
    if not resume:
        out.mkdir(parents=True,exist_ok=False)
    elif not (out/"run.json").is_file():
        raise FileNotFoundError(f"no existing run at {out}")
    with (out/".writer.lock").open("a") as writer:
        try:
            fcntl.flock(writer,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another writer is using {out}") from error
        return _run_smoke(cfg,out,method=method,resume=resume,interrupt=interrupt)


def _run_smoke(cfg, out, *, method, resume, interrupt):
    torch.set_num_threads(1)
    run_file = out/"run.json"
    metric_file = out/"episodes.jsonl"
    checkpoint_path = out/"checkpoint.pt"
    provenance = {"config":digest(asdict(cfg)), "source":source_digest(), "method":method,
                  "python":platform.python_version(), "torch":str(torch.__version__),
                  "numpy":np.__version__, "seed_scheme":"sha256-v1"}
    state = new_state(cfg,replicate=0)
    begin, metric_index, elapsed = 0, 0, 0.
    audits = []
    if resume:
        run = json.loads(run_file.read_text())
        if run["provenance"] != provenance:
            raise ValueError("run config, source, environment or method mismatch")
        if checkpoint_path.exists():
            ck = torch.load(checkpoint_path,weights_only=True)
            state.gate.load_state_dict(ck["gate"])
            state.optimizer.load_state_dict(ck["optimizer"])
            state.snapshot = ck["snapshot"]
            state.mean,state.scale,state.regression_temperature = ck["regression"]
            torch.set_rng_state(ck["torch_rng"])
            begin, metric_index, elapsed = ck["next_batch"],ck["metric_index"],ck["budget"]
            audits = ck.get("audits", [])
    else:
        run = {"type":"smoke", "schema_version":1,"run_id":out.name,
               "provenance":provenance, "config":asdict(cfg), "failed_attempts":[],
               "started_unix":time.time()}
    _trim_metrics(metric_file, metric_index)
    run["status"] = "running"
    write_json(run_file,run)
    committed = begin
    batch = begin
    start = time.perf_counter()
    try:
        if begin == 0 and method.startswith("trace_reg"):
            start = time.perf_counter()
            calibrate_regression(state,_tapes(cfg,split="development",bank="regression_calibration",ids=range(cfg.B)))
            elapsed += time.perf_counter()-start
        for batch in range(begin,cfg.updates):
            start = time.perf_counter()
            train = _tapes(cfg,split="development",bank="smoke_train",
                           ids=range(batch*cfg.B,(batch+1)*cfg.B))
            result = fit_batch(state,train,cfg,method=method,microbatch=cfg.B)
            fit_elapsed = time.perf_counter()-start
            validation = _tapes(cfg,split="validation",bank="smoke_eval",ids=range(cfg.B))
            rows = []
            for tape in validation:
                modes = ("fractional",) if method == "continuous_bptt" else (
                    "stochastic","deterministic","fractional")
                for mode in modes:
                    uniforms = reference_actions(state,tape,"evaluation")
                    score = score_episode(state,tape,method=method,mode=mode,uniforms=uniforms)
                    rows.append(dict(score,batch=batch,snapshot=state.snapshot,policy_mode=mode,
                                     episode_id=tape.episode.episode_id,policy_draw_id=0))
            if result["records"]:
                audit_file = f"audit-{batch:04d}.npz"
                _save_audits(out/audit_file,result["records"])
                audits.append(audit_file)
            append_rows(metric_file,rows)
            if interrupt == (batch,"before_checkpoint"):
                raise InterruptedError("forced before checkpoint publication")
            metric_index += len(rows)
            elapsed += fit_elapsed
            save_batch(out,state,metric_index,elapsed,next_batch=batch+1,audits=audits)
            committed = batch+1
            if interrupt == (batch,"after_checkpoint"):
                raise InterruptedError("forced after checkpoint publication")
    except (Exception, KeyboardInterrupt) as error:
        run["status"] = "interrupted" if isinstance(error,(InterruptedError,KeyboardInterrupt)) else "failed"
        run["failed_attempts"].append({"after_completed_snapshot":committed,
                                       "reason":str(error),"wall_seconds":time.perf_counter()-start,
                                       "replay_seconds":time.perf_counter()-start
                                       if committed <= batch else 0.})
        write_json(run_file,run)
        raise
    run.update(status="complete",updates=state.snapshot,fitting_seconds=elapsed,audits=audits,
               charged_fit_and_replay_seconds=elapsed+sum(a.get("replay_seconds",0.)
                                                         for a in run["failed_attempts"]),
               completed_unix=time.time())
    write_json(run_file,run)
    return run


def render_report(input_dir, out_dir):
    input_dir,out_dir = Path(input_dir),Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    data = json.loads((input_dir/"run.json").read_text())
    rows = []
    if data["type"] == "smoke":
        lines = ["# Smoke run", "", f"Status **{data['status']}**", ""]
        with (input_dir/"episodes.jsonl").open() as handle:
            checkpoint = input_dir/"checkpoint.pt"
            index = torch.load(checkpoint,weights_only=True)["metric_index"] if checkpoint.exists() else 0
            rows = [json.loads(next(handle)) for _ in range(index)]
        for mode in sorted({r["policy_mode"] for r in rows}):
            values = [r["loss_sum_nats"]/r["query_count"] for r in rows
                      if r["policy_mode"]==mode and r["snapshot"]==data.get("updates")]
            if values:
                lines.append(f"- {mode} NLL {np.mean(values):.6f} nats/query at the final snapshot.")
        for attempt in data["failed_attempts"]:
            lines.append(f"- Recorded attempt {attempt['reason']}.")
    elif data["type"] == "direct":
        from .direct import summarize

        with (input_dir / "episodes.jsonl").open() as handle:
            summary = summarize(data, [json.loads(line) for line in handle])
        rows = summary["rows"]
        lines = ["# Direct learning comparison", "", "NLL in nats per query, lower is better.", "",
                 "| Condition | Budget | Method | NLL | Accuracy | Mean write strength |",
                 "|---|---|---|---:|---:|---:|"]
        for row in rows:
            lines.append("| {condition} | {budget} | {method} | {nll:.5f} | {accuracy:.4f} | "
                         "{write_strength:.4f} |".format(**row))
        lines += ["", f"Fund a larger learning study under the fixed rule: {summary['fund_larger_study']}."]
    else:
        from .study import regenerate_headroom

        data = regenerate_headroom(input_dir,data)
        lines = [data["title"], "", f"Status **{data['status']}**", ""]
        lines.extend(data["summary"])
        rows = data["rows"]
    if rows:
        names = list(dict.fromkeys(key for row in rows for key in row if key != "slices"))
        with (out_dir/"metrics.csv").open("w",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=names,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    lines += ["", f"Run record `{input_dir / 'run.json'}`.", ""]
    report = out_dir/"report.md"
    report.write_text("\n".join(lines))
    return report
