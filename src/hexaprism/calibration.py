"""Monotone logistic calibration of the event that the selected answer is correct."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


def key(question):
    return hashlib.sha256(" ".join(question.casefold().split()).encode()).hexdigest()


def logodds(p):
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Support outside [0,1]")
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-40, min(40, x))))


@dataclass(frozen=True)
class Calibration:
    identity: str
    mean: float
    scale: float
    intercept: float
    slope: float
    n: int
    rate: float
    training: tuple[str, ...] = ()

    def __post_init__(self):
        if (
            not self.identity
            or self.scale <= 0
            or self.slope < 0
            or not 0 <= self.rate <= 1
            or self.n < 2
        ):
            raise ValueError("Invalid calibration")
        if not all(map(math.isfinite, (self.mean, self.scale, self.intercept, self.slope))):
            raise ValueError("Non-finite coefficients")

    def predict(self, support, identity):
        if identity != self.identity:
            raise ValueError("Calibration belongs to another model, prompt or strategy")
        return sigmoid(self.intercept + self.slope * (logodds(support) - self.mean) / self.scale)

    def save(self, path):
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        obj["training"] = tuple(obj["training"])
        return cls(**obj)


def fit(samples, identity, training=()):
    """Fit on development data only. Input pairs are (support, exact_match)."""
    pairs = list(samples)
    n = len(pairs)
    if n < 2 or any(y not in (0, 1) for _, y in pairs):
        raise ValueError("Expected at least two labelled samples")
    training = tuple(training)
    if training and (len(training) != n or len(set(training)) != n):
        raise ValueError("Invalid calibration IDs")
    z = [logodds(x) for x, _ in pairs]
    mean = sum(z) / n
    scale = max(0.01, math.sqrt(sum((a - mean) ** 2 for a in z) / n))
    z = [(a - mean) / scale for a in z]
    y = [float(b) for _, b in pairs]
    # Two-parameter logistic regression with ridge regularization on the slope.
    b, w = 0.0, 0.0
    for _ in range(60):
        p = [sigmoid(b + w * a) for a in z]
        d = [v * (1 - v) for v in p]
        g0 = sum(a - t for a, t in zip(p, y)) + 0.01 * b
        g1 = sum((a - t) * x for a, t, x in zip(p, y, z)) + 2 * w
        h00 = sum(d) + 0.01
        h01 = sum(a * x for a, x in zip(d, z))
        h11 = sum(a * x * x for a, x in zip(d, z)) + 2
        det = h00 * h11 - h01**2
        dw = (h00 * g1 - h01 * g0) / det
        db = (h11 * g0 - h01 * g1) / det
        if w - dw < 0:
            dw = w
            db = (g0 - h01 * dw) / h00
        b -= db
        w = max(0.0, w - dw)
        if max(abs(db), abs(dw)) < 1e-10:
            break
    return Calibration(identity, mean, scale, b, w, n, sum(y) / n, training)
