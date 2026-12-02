from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .audit import audit_episode, select_anchors
from .learn import Gate, gate_loss, regression_loss
from .memory import delta_step, read
from .stream import seed


@dataclass
class FitState:
    gate: Gate
    optimizer: torch.optim.Optimizer
    cfg: object
    replicate: int
    snapshot: int = 0
    mean: float = 0.
    scale: float = 1.
    regression_temperature: float = 1.


def new_state(cfg, *, replicate, device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed(cfg.master_seed, "initialization", replicate))
        gate = Gate(cfg.F).to(device)
    return FitState(gate, torch.optim.Adam(gate.parameters(), lr=cfg.learning_rate),
                    cfg, replicate)


def _utilities(state, tape, method):
    outputs = state.gate(tape.features)
    if method in {"trace_reg", "trace_reg_huber"}:
        utility = outputs * state.scale + state.mean
        return utility, (utility / state.regression_temperature).sigmoid()
    return outputs, outputs.sigmoid()


@torch.no_grad()
def gate_actions(state, tape, mode, uniforms, *, method="trace_pg", force=None):
    logits, p = _utilities(state, tape, method)
    if mode == "stochastic":
        u = torch.as_tensor(uniforms, device=p.device, dtype=torch.float64
                            if p.device.type == "cpu" else p.dtype)
        a = (u < p).to(p.dtype)
    elif mode == "deterministic":
        a = (logits > 0).to(p.dtype)
    elif mode == "fractional":
        a = p
    else:
        raise ValueError(f"unknown deployment mode {mode}")
    if force:
        for index, value in force.items():
            a[index] = value
    return a


def reference_actions(state, tape, domain):
    return np.random.default_rng(seed(state.cfg.master_seed, domain, state.replicate,
                                      tape.episode.family, tape.episode.episode_id)).random(len(tape.labels))


def collect_records(state, tapes, cfg, *, engine, method, reference=False, target_kind="episode_Q", H=None):
    records = []
    for tape in tapes:
        rng = np.random.default_rng(seed(cfg.master_seed, "audit", state.replicate,
                                         tape.episode.family, tape.episode.episode_id))
        anchors, pi = select_anchors(tape.writes, cfg.K, rng)
        uniforms = reference_actions(state, tape, "training_actions")
        actions = uniforms < .5 if reference else gate_actions(state,tape,"stochastic",uniforms,method=method)
        records.extend(audit_episode(tape, actions, anchors, pi=pi, cfg=cfg, engine=engine,
                                     target_kind=target_kind, H=H, snapshot_id=state.snapshot))
    return records


def calibrate_regression(state, tapes):
    records = collect_records(state,tapes,state.cfg,engine="trace",method="trace_reg",reference=True)
    if not records:
        raise ValueError("Trace-Reg calibration requires write candidates")
    values = np.array([a.effect for a in records])
    weights = np.array([1/a.pi for a in records])
    state.mean = float(np.average(values, weights=weights))
    sd = float(np.sqrt(np.average((values-state.mean)**2, weights=weights)))
    state.scale = sd if sd > 1e-12 else 1.
    state.regression_temperature = state.scale
    with torch.no_grad():
        state.gate[-1].weight.zero_()
        state.gate[-1].bias.fill_(-state.mean/state.scale)


def continuous_losses(gate, tapes, cfg):
    keys = torch.stack([t.keys for t in tapes], dim=1)
    values = torch.stack([t.values for t in tapes], dim=1)
    features = torch.stack([t.features for t in tapes], dim=1)
    labels = torch.stack([t.targets for t in tapes], dim=1)
    strengths = gate(features).sigmoid() * labels.lt(0)
    matrix = keys.new_zeros(len(tapes), cfg.dv, cfg.dk)
    logits = []
    for key, value, strength in zip(keys, values, strengths):
        logits.append(cfg.temperature * read(matrix,key)[:, :cfg.C])
        matrix = delta_step(matrix,key,value,strength,cfg.lam,cfg.beta)
    losses = F.cross_entropy(torch.stack(logits).flatten(0,1), labels.flatten(),
                             ignore_index=-1, reduction="none").reshape_as(labels)
    return losses.sum(0) / labels.ge(0).sum(0).clamp(min=1)


def query_reads(tape, cfg, actions):
    """CPU rollout for scoring. Read before applying each event's update."""
    matrix = np.zeros((cfg.dv, cfg.dk), dtype=np.float32)
    rows, labels = [], []
    for key, value, strength, y in zip(tape.keys.cpu().numpy(), tape.values.cpu().numpy(),
                                       actions, tape.labels, strict=True):
        if y >= 0:
            rows.append((matrix @ key)[:cfg.C])
            labels.append(y)
        matrix *= cfg.lam
        if y < 0 and strength:
            matrix += (strength * cfg.beta) * np.outer(value - matrix @ key, key)
    return np.asarray(rows, dtype=matrix.dtype).reshape(-1, cfg.C), np.asarray(labels, dtype=int)


def disarm_loss(logits, uniforms, score):
    """Surrogate whose gradient estimates the expected binary episode loss."""
    detached = logits.detach()
    probabilities = detached.sigmoid().cpu().numpy().astype(np.float64)
    minus = uniforms < probabilities
    plus = uniforms > 1 - probabilities
    difference = score(plus) - score(minus)
    signed_disagreement = (plus != minus) * (1 - 2 * minus.astype(int))
    coefficient = .5 * difference * detached.abs().sigmoid()
    return (coefficient * logits.new_tensor(signed_disagreement) * logits).sum()


def _disarm_episode(state, tape, cfg):
    indices = list(tape.writes)
    logits = state.gate(tape.features[indices])
    uniforms = reference_actions(state, tape, "training_actions")[indices]

    def score(bits):
        actions = np.zeros(len(tape.labels), dtype=bool)
        actions[indices] = bits
        reads, labels = query_reads(tape, cfg, actions)
        if not len(labels):
            return 0.
        scores = cfg.temperature * reads
        return float((np.logaddexp.reduce(scores, axis=1)
                      - scores[np.arange(len(labels)), labels]).mean())

    return disarm_loss(logits, uniforms, score)


def fit_batch(state, episodes, cfg, *, method, microbatch, target_kind="episode_Q", H=None,
              effect_transform=None):
    if not episodes or microbatch <= 0:
        raise ValueError("nonempty episodes and positive microbatch required")
    start = perf_counter()
    state.optimizer.zero_grad(set_to_none=True)
    total = 0.
    records = []
    if method == "continuous_bptt":
        for start_at in range(0,len(episodes),microbatch):
            batch = episodes[start_at:start_at+microbatch]
            loss = continuous_losses(state.gate, batch, cfg).sum() / len(episodes)
            loss.backward()
            total += loss.detach().item()
    elif method == "disarm":
        for tape in episodes:
            loss = _disarm_episode(state, tape, cfg) / len(episodes)
            loss.backward()
            total += loss.detach().item()
    else:
        engines = {"trace_pg":"trace", "dense_cf":"dense", "derivative_trace":"derivative",
                   "trace_reg":"trace","trace_reg_huber":"trace"}
        records = collect_records(state,episodes,cfg,engine=engines[method],method=method,
                                  target_kind=target_kind,H=H)
        if records:
            parameter = next(state.gate.parameters())
            effects = effect_transform(records) if effect_transform else [r.effect for r in records]
            weight_sum = math.fsum(1/r.pi for r in records)
            ids = [t.episode.episode_id for t in episodes]
            if len(set(ids)) != len(ids):
                raise ValueError("episode IDs must be unique within an effective batch")
            for offset in range(0,len(ids),microbatch):
                members = set(ids[offset:offset+microbatch])
                indices = [i for i,r in enumerate(records) if r.episode_id in members]
                if not indices:
                    continue
                h = torch.stack([records[i].h for i in indices]).to(parameter)
                target = parameter.new_tensor([effects[i] for i in indices])
                pi = parameter.new_tensor([records[i].pi for i in indices])
                output = state.gate(h)
                if method in {"trace_reg","trace_reg_huber"}:
                    loss = regression_loss(output,(target-state.mean)/state.scale,pi,
                                           huber=method=="trace_reg_huber",
                                           weight_sum=weight_sum)
                else:
                    loss = gate_loss(output.sigmoid(),target,pi,len(episodes))
                loss.backward()
                total += loss.detach().item()
    if not math.isfinite(total) or any(p.grad is not None and not p.grad.isfinite().all()
                                       for p in state.gate.parameters()):
        raise FloatingPointError("nonfinite training update")
    state.optimizer.step()
    state.snapshot += 1
    return {"objective": total, "fit_seconds": perf_counter()-start, "records":records}


def predict_rollout(tape, cfg, actions):
    keys = tape.keys.detach().cpu().numpy()
    values = tape.values.detach().cpu().numpy()
    if isinstance(actions,torch.Tensor):
        actions = actions.detach().cpu().numpy()
    matrix = np.zeros((cfg.dv,cfg.dk),dtype=keys.dtype)
    scores = []
    last_accepted = {}
    last_class_report, last_observation = {}, {}
    accepted = 0
    for event,k,v,a,y in zip(tape.episode.events,keys,values,actions,tape.labels):
        t, key = event.index, event.key_id
        if y >= 0:
            logits = cfg.temperature * (matrix @ k)[:cfg.C]
            scores.append(query_score(t,key,y,logits,last_class_report,last_observation,last_accepted))
        matrix *= cfg.lam
        if y < 0:
            last_class_report[key,event.reported_class] = t
            last_observation[key] = tape.episode.private.get(t,{})
            if a:
                matrix += (a*cfg.beta) * np.outer(v-matrix@k,k)
                accepted += int(a == 1)
                last_accepted[key] = t
    row = aggregate_episode(scores,accepted,len(tape.writes))
    row["write_strength_sum"] = float(sum(actions[t] for t in tape.writes))
    return row


def query_score(t,key,y,logits,last_class_report,last_observation,last_accepted):
    previous = last_observation.get(key,{})
    return (float(np.logaddexp.reduce(logits) - logits[y]),int(logits.argmax()==y),
            t-last_class_report[key,y] if (key,y) in last_class_report else None,
            t-last_accepted[key] if key in last_accepted else None,
            previous.get("changed",False), previous.get("corrupt",False))


def aggregate_episode(scores,accepted,candidates):
    slices = {}
    for loss,correct,age,write_age,changed,corrupt in scores:
        for label in (_age_label("report",age),_age_label("write",write_age),
                      "last_report_changed" if changed else "last_report_unchanged",
                      "last_report_corrupt" if corrupt else "last_report_other"):
            row=slices.setdefault(label,{"loss_sum_nats":0.,"query_count":0,"correct_count":0})
            row["loss_sum_nats"] += loss
            row["query_count"] += 1
            row["correct_count"] += correct
    return {"loss_sum_nats":sum(r[0] for r in scores),
            "correct_count":sum(r[1] for r in scores),"query_count":len(scores),
            "accepted_writes":accepted,"candidates":candidates,"slices":slices}


def _age_label(prefix,age):
    if age is None:
        return prefix+"_never"
    for upper in (16,64,256):
        if age <= upper:
            return f"{prefix}_le_{upper}"
    return prefix+"_gt_256"


def score_episode(state, tape, *, method, mode, uniforms):
    if method == "continuous_bptt":
        mode = "fractional"
    actions = gate_actions(state,tape,mode,uniforms,method=method)
    return predict_rollout(tape,state.cfg,actions)
