import torch
from torch import nn


class Gate(nn.Sequential):
    def __init__(self, F, width=32):
        super().__init__(nn.Linear(F, width), nn.Tanh(), nn.Linear(width, 1))
        with torch.no_grad():
            self[-1].weight.mul_(.1)
            self[-1].bias.zero_()

    def forward(self, features):
        return super().forward(features).squeeze(-1)


def gate_loss(p, effects, inclusion, B):
    return -(effects.detach() / inclusion * p).sum() / B


def regression_loss(prediction, effects, inclusion, *, huber=False, weight_sum=None):
    target = effects.detach()
    if huber:
        errors = nn.functional.huber_loss(prediction, target, reduction="none")
    else:
        errors = (prediction - target).square()
    weights = inclusion.reciprocal()
    return (errors * weights).sum() / (weights.sum() if weight_sum is None else weight_sum)
