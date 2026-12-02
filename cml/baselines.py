import numpy as np

from .train import aggregate_episode, query_score


class Dictionary:
    def __init__(self, cfg, kind, *, budget, smoothing, decay, admission, weight):
        if kind not in {"last","counts"} or admission not in {"all","source"}:
            raise ValueError("invalid dictionary mode")
        if not (0 < smoothing and (kind != "last" or smoothing < 1/cfg.C)
                and 0 <= decay <= 1 and weight > 0):
            raise ValueError("invalid dictionary parameters")
        self.C, self.kind = cfg.C, kind
        self.smoothing, self.decay = smoothing, decay
        self.admission, self.weight = admission, weight
        if budget < 4*cfg.Nkeys:
            raise ValueError("dictionary budget must cover the index")
        width = 4 if kind == "last" else 4*cfg.C
        capacity = min(cfg.Nkeys,(budget-4*cfg.Nkeys)//(12+width))
        self.index = np.full(cfg.Nkeys,-1,dtype=np.int32)
        self.keys = np.full(capacity,-1,dtype=np.int32)
        self.last = np.full(capacity,-1,dtype=np.int32)
        self.count = np.zeros(capacity,dtype=np.int32)
        self.values = np.zeros(capacity if kind == "last" else (capacity,cfg.C),
                               dtype=np.int32 if kind == "last" else np.float32)

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (self.index,self.keys,self.last,self.count,self.values))

    def observe(self,key,label,source,t):
        i = self.index[key]
        if i >= 0:
            self.last[i] = t
            self.count[i] += 1
        if len(self.keys) == 0 or (self.admission == "source" and not source):
            return False
        if i < 0:
            i = int(self.last.argmin())
            if self.keys[i] >= 0:
                self.index[self.keys[i]] = -1
            self.index[key] = i
            self.keys[i] = key
            self.last[i] = t
            self.count[i] = 1
            self.values[i] = 0
        if self.kind == "last":
            self.values[i] = label
        else:
            self.values[i] *= self.decay
            self.values[i,label] += self.weight if source else 1.
        return True

    def predict(self,key,t):
        i = self.index[key]
        if i < 0:
            return np.full(self.C,1/self.C)
        self.last[i] = t
        self.count[i] += 1
        if self.kind == "counts":
            value = self.values[i].astype(np.float64) + self.smoothing
            return value / value.sum()
        value = np.full(self.C,self.smoothing)
        value[self.values[i]] = 1-(self.C-1)*self.smoothing
        return value


def dictionary_episode(tape,cfg,kind,params,budget):
    cache = Dictionary(cfg,kind,budget=budget,**params)
    last_accepted, last_reports, last_observation = {}, {}, {}
    scores, accepted = [], 0
    for event,y in zip(tape.episode.events,tape.labels):
        t,key = event.index,event.key_id
        if y >= 0:
            logits = np.log(cache.predict(key,t))
            scores.append(query_score(t,key,y,logits,last_reports,last_observation,last_accepted))
        else:
            last_reports[key,event.reported_class] = t
            last_observation[key] = tape.episode.private.get(t,{})
            if cache.observe(key,event.reported_class,event.source_cue,t):
                last_accepted[key] = t
                accepted += 1
    return aggregate_episode(scores,accepted,len(tape.writes))
