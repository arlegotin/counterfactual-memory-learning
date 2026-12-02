from dataclasses import dataclass
import hashlib
import heapq
import json
import math

import numpy as np


def seed(master, *namespace):
    payload = json.dumps([master, *namespace], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


@dataclass(frozen=True)
class PublicEvent:
    index: int
    kind: str
    key: np.ndarray
    key_id: int
    reported_class: int | None = None
    source_cue: int | None = None
    relevance_cue: int | None = None


@dataclass(frozen=True)
class Episode:
    events: tuple[PublicEvent, ...]
    labels: dict[int, int]
    private: dict[int, dict]
    family: int
    episode_id: int

    @property
    def Q(self):
        return len(self.labels)

    @property
    def candidates(self):
        return tuple(e.index for e in self.events if e.kind == "observation")

    @property
    def digest(self):
        rows = [[e.index, e.kind, e.key.tolist(), e.key_id, e.reported_class,
                 e.source_cue, e.relevance_cue] for e in self.events]
        return hashlib.sha256(json.dumps([rows, self.labels], sort_keys=True).encode()).hexdigest()


class RawHistory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.count = np.zeros(cfg.Nkeys, dtype=np.int32)
        self.last = np.full(cfg.Nkeys, -1, dtype=np.int32)

    def features(self, event):
        cfg = self.cfg
        result = np.zeros(cfg.F, dtype=np.float32)
        result[:cfg.dk] = event.key
        result[cfg.dk + event.reported_class] = 1
        previous = self.last[event.key_id]
        result[-5:] = (event.source_cue, event.relevance_cue,
                       math.log1p(self.count[event.key_id]) / math.log1p(cfg.T),
                       (event.index - previous) / cfg.T if previous >= 0 else 1,
                       event.index / max(1, cfg.T - 1))
        return result

    def observe(self, event):
        if event.kind == "observation":
            self.count[event.key_id] += 1
            self.last[event.key_id] = event.index


def _norm(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-norm key")
    return rows / norms


def _different(rng, cls, C):
    number = int(rng.integers(C - 1))
    return number + int(number >= cls)


def make_episode(cfg, *, split, replicate, bank, episode_id, condition="iid"):
    if condition not in {"iid", "long_delay", "reliability"}:
        raise ValueError(f"unknown condition {condition}")
    family = seed(cfg.master_seed, split, replicate, bank, "codebook")
    codebook = np.random.default_rng(family)
    centers = _norm(codebook.normal(size=(cfg.clusters, cfg.dk)))
    noise = _norm(codebook.normal(size=(cfg.Nkeys, cfg.dk)))
    group = codebook.integers(cfg.clusters, size=cfg.Nkeys)
    rho = 0 if condition == "reliability" else cfg.rho
    raw = _norm(math.sqrt(rho) * centers[group] + math.sqrt(1 - rho) * noise)
    raw.flags.writeable = False
    generators = [np.random.default_rng(seed(cfg.master_seed, split, replicate, bank,
                                            episode_id, purpose))
                  for purpose in ("truth", "schedule", "reports", "tickets")]
    truth_rng, schedule, reports, ticket_rng = generators
    active = schedule.choice(cfg.Nkeys, cfg.A, replace=False)
    weights = np.exp(schedule.normal(size=cfg.A))
    sampled = schedule.choice(active, cfg.T, p=weights / weights.sum())
    queries = {start + int(schedule.integers(4)) for start in range(32, cfg.T, 4)}
    truth = truth_rng.integers(cfg.C, size=cfg.Nkeys)
    hot = ticket_rng.random(cfg.Nkeys) < .25
    queue = []
    observed = np.zeros(cfg.Nkeys, dtype=bool)
    events, labels, private = [], {}, {}
    short_prob, lower, upper = (.3, 129, 384) if condition == "long_delay" else (.7, 65, 256)
    for i, candidate in enumerate(sampled):
        if i in queries:
            origin = None
            if queue and queue[0][0] <= i:
                due, _, key, origin = heapq.heappop(queue)
                private[i] = {"ticket_origin": origin, "ticket_due": due}
            else:
                ids = np.flatnonzero(observed)
                pref = np.where(hot[ids], 4., 1.)
                key = int(ticket_rng.choice(ids, p=pref / pref.sum()))
                private[i] = {"ticket_origin": None}
            labels[i] = int(truth[key])
            events.append(PublicEvent(i, "query", raw[key], key))
            continue
        key = int(candidate)
        changed = truth_rng.random() < .02
        if changed:
            truth[key] = _different(truth_rng, truth[key], cfg.C)
        quality = reports.random() < .7
        correct = reports.random() < (.98 if quality else .55)
        label = int(truth[key]) if correct else _different(reports, truth[key], cfg.C)
        source = int(quality != (reports.random() >= .75))
        relevance = int(hot[key] != (reports.random() >= .75))
        events.append(PublicEvent(i, "observation", raw[key], key, label, source, relevance))
        private[i] = {"changed": bool(changed), "corrupt": not correct, "truth": int(truth[key])}
        observed[key] = True
        if ticket_rng.random() < (.6 if hot[key] else .05):
            if condition == "reliability" or ticket_rng.random() < short_prob:
                stop = 17 if condition == "reliability" else 65
                delay = min(stop - 1, int(math.exp(ticket_rng.uniform(0, math.log(stop)))))
            else:
                delay = int(ticket_rng.integers(lower, upper + 1))
            heapq.heappush(queue, (i + delay, ticket_rng.random(), key, i))
            private[i]["requested_delay"] = delay
    return Episode(tuple(events), labels, private, family, episode_id)


def demonstration(cfg, name):
    if name != "clean":
        raise ValueError(f"unknown control {name}")
    events, labels = [], {}
    n = min(cfg.dk, cfg.C, 16, cfg.Nkeys)
    for key in range(n):
        vec = np.eye(1, cfg.dk, key)[0]
        events.append(PublicEvent(2 * key, "observation", vec, key, key, 1, 1))
        events.append(PublicEvent(2 * key + 1, "query", vec, key))
        labels[2 * key + 1] = key
    return Episode(tuple(events), labels, {}, 0, 0)
