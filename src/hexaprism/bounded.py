"""Early exit for a bounded, equal-weight voting ensemble."""

import math
import sys
from dataclasses import dataclass

from .choices import LETTERS, Score, View, one_view, softmax, validate


@dataclass(frozen=True)
class BoundedDecision:
    index: int
    answer: str
    used: int
    budget: int
    margin_lower_bound: float
    tied: bool
    views: tuple[View, ...]

    @property
    def label(self):
        return LETTERS[self.index]

    @property
    def saved(self):
        return self.budget - self.used


class Centre:
    """Sum one unit of mass per view. A strict lead above remaining mass is irreversible."""

    def __init__(self, options: tuple[str, ...]):
        self.options = options
        self.n = len(options)
        self.views = []
        self.mass = []

    def add(self, view: View, early: bool = True) -> BoundedDecision | None:
        if len(self.views) >= self.n or view.shift != len(self.views):
            raise ValueError("Each shift must be added once in sequence")
        if self.views and self.views[0].kind != view.kind:
            raise ValueError("Scorer type changed")
        if len(view.scores) != self.n or view.kind not in ("logit", "vote"):
            raise ValueError("Malformed view")
        if view.kind == "vote" and (set(view.scores) != {0.0, 1.0} or sum(view.scores) != 1):
            raise ValueError("Invalid vote")
        p = softmax(view.scores) if view.kind == "logit" else view.scores
        if not all(0 <= x <= 1 for x in p):
            raise ValueError("Invalid mass")
        self.mass.append(p)
        self.views.append(view)
        sums = [math.fsum(col) for col in zip(*self.mass)]
        ranking = sorted(range(self.n), key=lambda i: (-sums[i], self.options[i]))
        lead = sums[ranking[0]] - sums[ranking[1]]
        left = self.n - len(self.views)
        # Keep a guard band for rounding when the margin touches the bound.
        guard = 64 * sys.float_info.epsilon * self.n
        if left and (not early or lead <= left + guard):
            return None
        index = ranking[0]
        return BoundedDecision(
            index,
            self.options[index],
            len(self.views),
            self.n,
            max(0.0, (lead - left - guard) / self.n),
            lead == 0,
            tuple(self.views),
        )


def bounded(scorer: Score, question: str, options, *, early: bool = True) -> BoundedDecision:
    """Same winner as a full mean of probabilities (or label votes) for the same views.

    This is distinct from averaging logits. It makes no claim about factual truth.
    """
    question, opts = validate(question, options)
    centre = Centre(opts)
    for k in range(len(opts)):
        result = centre.add(one_view(scorer, question, opts, k), early)
        if result is not None:
            return result
    raise RuntimeError("Missing decision")
