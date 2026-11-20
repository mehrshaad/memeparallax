from __future__ import annotations

import math

import numpy as np


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2 * tail))


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def kappa(y, pred) -> np.ndarray:
    y, pred = np.asarray(y), np.asarray(pred)
    observed = (y == pred).mean(-1)
    expected = y.mean(-1) * pred.mean(-1) + (1 - y.mean(-1)) * (1 - pred.mean(-1))
    return np.where(expected < 1, (observed - expected) / np.maximum(1 - expected, 1e-12), 0.0)
