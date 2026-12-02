from dataclasses import dataclass

import numpy as np
import torch

from .memory import correction, read, reference_step
from .stream import RawHistory


@dataclass(frozen=True)
class Tape:
    episode: object
    keys: torch.Tensor
    values: torch.Tensor
    features: torch.Tensor
    targets: torch.Tensor
    writes: tuple[int, ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class AuditRecord:
    anchor: int
    action: int
    h: torch.Tensor
    pi: float
    raw_sum: float
    denominator: int
    effect: float
    target_kind: str
    H: int | None
    n_scored: int
    right_censored: bool
    snapshot_id: int
    episode_id: int
    late_sum: float
    late_abs: float
    total_abs: float


def compile_episode(ep, cfg, *, dtype=torch.float32, device="cpu"):
    keys = np.stack([e.key for e in ep.events])
    values = np.zeros((len(ep.events), cfg.dv))
    features = np.zeros((len(ep.events), cfg.F))
    history = RawHistory(cfg)
    labels = []
    for pos, event in enumerate(ep.events):
        if event.index != pos:
            raise ValueError("tape must use contiguous real-event indices")
        if event.kind == "observation":
            values[pos, event.reported_class] = 1
            features[pos] = history.features(event)
            history.observe(event)
            labels.append(-1)
        elif event.kind == "query":
            labels.append(ep.labels[pos])
        else:
            raise ValueError("unrecognized public event kind")
    def tensor(arr):
        return torch.as_tensor(arr, dtype=dtype, device=device)
    return Tape(ep, tensor(keys), tensor(values), tensor(features),
                torch.tensor(labels, dtype=torch.long, device=device),
                ep.candidates, tuple(labels))


def select_anchors(candidate_indices, K, rng):
    if K <= 0:
        raise ValueError("positive anchor count required")
    if len(candidate_indices) == 0:
        return [], None
    k = min(K, len(candidate_indices))
    return sorted(map(int, rng.choice(candidate_indices, k, replace=False))), k / len(candidate_indices)


def _nll(logits, y):
    return torch.logsumexp(logits, dim=-1) - logits[..., y]


@torch.no_grad()
def audit_episode(tape, actions, anchors, *, pi, cfg, engine, target_kind, H=None, snapshot_id):
    if engine not in {"trace", "dense", "derivative"}:
        raise ValueError("scalar delta audit engine required")
    if target_kind == "episode_Q":
        if H is not None:
            raise ValueError("episode_Q uses the full remaining episode")
    elif target_kind not in {"window_H", "truncated_Q"} or not isinstance(H, int) or H <= 0:
        raise ValueError("window targets require a positive integer horizon")
    if not anchors:
        return []
    if not 0 < pi <= 1 or len(set(anchors)) != len(anchors) or not set(anchors) <= set(tape.writes):
        raise ValueError("invalid anchor sample")
    if isinstance(actions, torch.Tensor):
        actions = actions.detach().cpu().tolist()
    writes = set(tape.writes)
    if len(actions) != len(tape.labels) or any(actions[t] not in (0,1) for t in writes):
        raise ValueError("audit requires a binary factual action tape")
    keys, values = tape.keys, tape.values
    matrix = keys.new_zeros(cfg.dv, cfg.dk)
    tags = sorted(anchors)
    positions = {t: j for j, t in enumerate(tags)}
    signs = keys.new_tensor([2 * actions[t] - 1 for t in tags])
    transported = keys.new_zeros(len(tags), cfg.dk)
    projected = keys.new_zeros(len(tags), cfg.C)
    shadows = keys.new_zeros(len(tags), cfg.dv, cfg.dk) if engine == "dense" else None
    result = [[] for _ in tags]
    active = 0

    for s, (key, value, y) in enumerate(zip(keys, values, tape.labels)):
        if y >= 0 and active:
            eligible = [j for j in range(active) if H is None or s - tags[j] <= H]
            if eligible:
                logits = cfg.temperature * read(matrix, key)[:cfg.C]
                if shadows is not None:
                    alternate = cfg.temperature * read(shadows[eligible], key)[:, :cfg.C]
                    increments = signs[eligible] * (_nll(alternate, y) - _nll(logits, y))
                else:
                    diff = projected[eligible] * (transported[eligible] @ key).unsqueeze(-1)
                    if engine == "derivative":
                        grad = logits.softmax(-1)
                        grad[y] -= 1
                        increments = -(diff @ grad)
                    else:
                        alternate = logits - signs[eligible, None] * diff
                        increments = signs[eligible] * (_nll(alternate, y) - _nll(logits, y))
                for j, gain in zip(eligible, increments.unbind()):
                    result[j].append((s - tags[j], gain))
        if y >= 0:
            matrix = cfg.lam * matrix
            if shadows is not None:
                shadows[:active] *= cfg.lam
            else:
                transported[:active] *= cfg.lam
            continue
        action = actions[s]
        pre, residual = correction(matrix, key, value, cfg.lam, cfg.beta)
        if shadows is not None:
            old = shadows[:active]
            old *= cfg.lam
            if action:
                old += cfg.beta * (value - read(old, key)).unsqueeze(-1) * key
        else:
            old = transported[:active]
            old *= cfg.lam
            if action:
                old -= cfg.beta * (old @ key).unsqueeze(-1) * key
        update = residual.unsqueeze(-1) * key
        matrix = pre + update if action else pre
        if s in positions:
            if shadows is not None:
                shadows[active] = pre if action else pre + update
            else:
                transported[active] = key
                projected[active] = cfg.temperature * residual[:cfg.C]
            active += 1
    denominator = H if target_kind == "window_H" else sum(y >= 0 for y in tape.labels)
    records = []
    for t, row in zip(tags, result):
        gains = torch.stack([x[1] for x in row]).cpu().double().numpy() if row else np.array([])
        late = gains[np.array([age > 64 for age, _ in row], dtype=bool)]
        total = float(gains.sum())
        records.append(AuditRecord(t, int(actions[t]), tape.features[t].detach().cpu(), pi, total,
                                   denominator, total / denominator if denominator else 0.,
                                   target_kind, H, len(row), H is not None and t + H >= len(tape.labels),
                                   snapshot_id, tape.episode.episode_id, float(late.sum()),
                                   float(np.abs(late).sum()), float(np.abs(gains).sum())))
    return records


def numpy_oracle(ep, cfg, actions, anchor, *, reader=None):
    if reader is None:
        def reader(vector):
            return cfg.temperature * vector[:cfg.C]
    outcomes = []
    for forced in (0, 1):
        matrix = np.zeros((cfg.dv, cfg.dk))
        losses = []
        for event in ep.events:
            t = event.index
            if event.kind == "query":
                if t > anchor:
                    logits = reader(matrix @ event.key)
                    losses.append(np.logaddexp.reduce(logits) - logits[ep.labels[t]])
                matrix *= cfg.lam
            else:
                value = np.zeros(cfg.dv)
                value[event.reported_class] = 1
                matrix = reference_step(matrix, event.key, value,
                                        forced if t == anchor else actions[t], cfg.lam, cfg.beta)
        outcomes.append(sum(losses))
    return (outcomes[0] - outcomes[1]) / ep.Q if ep.Q else 0.
