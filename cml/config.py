from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Config:
    T: int = 512
    dk: int = 64
    dv: int = 64
    C: int = 32
    Nkeys: int = 256
    A: int = 128
    clusters: int = 16
    K: int = 8
    B: int = 16
    updates: int = 2
    master_seed: int = 20261202
    rho: float = .35
    lam: float = .995
    beta: float = .5
    temperature: float = 4.
    learning_rate: float = .001

    def __post_init__(self):
        minimum = {"T": 36, "dk": 1, "dv": 2, "C": 2, "Nkeys": 1, "A": 1,
                   "clusters": 1, "K": 1, "B": 1, "updates": 1, "master_seed": 0}
        for name, lower in minimum.items():
            value = getattr(self, name)
            if type(value) is not int or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        if (self.T - 32) % 4 or self.C > self.dv or self.A > self.Nkeys:
            raise ValueError("invalid schedule or dimensions")
        for value in (self.rho, self.lam, self.beta):
            if not 0 <= value <= 1:
                raise ValueError("rho, lam and beta must be in [0, 1]")
        for value in (self.temperature, self.learning_rate):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("temperature and learning_rate must be finite and positive")

    @property
    def F(self):
        return self.dk + self.C + 5


def load_config(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.pop("schema_version", None) != 1:
        raise ValueError("expected config schema_version 1")
    if set(data).difference(field.name for field in fields(Config)):
        raise ValueError("unknown configuration fields")
    return Config(**data)
