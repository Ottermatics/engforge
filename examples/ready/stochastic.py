"""A design under a random load — class 6, optimization under uncertainty (common random numbers)

A part's cost grows as its size d strays from 3, and a random load xi adds sigma * d * xi on top.
Which d is best on average? The average is estimated over a fixed set of draws. The draws are
inputs (seeds), not calls to a random generator inside the solve, so every evaluation of the design
sees the same draws: the sample average is one smooth function of d, and a gradient-based solve
converges on it. Two runs give the same answer.

What changed from today's interface:
- The design is one problem with its unknown (`vars="d"`) and objective (`obj="y"`) named at the
  call. Opened as a block, the solve lays out one `eval` per seed; each evaluation of the design
  runs them all and sums y read at the end of each (XI.9). Today that loop is written by hand in a
  property or procedure, or the solve sits inside scipy outside the model.
- The randomness is an input: `seed` is a field like any other, so a draw is part of the state an
  evaluation reads, never a side effect of evaluating.

Not ready yet:
- Today `s.solve(vars="d", obj="y")` runs before the block is entered (Python evaluates the call
  first) and raises "AssertionError: bad input vars" (solveable.py:275): a verb takes no
  vars=/obj=, and the Result it returns is no context manager; needs XI.9 (nested problems).
"""

import numpy

from engforge import System, forge, field
from engforge.properties import system_property


@forge
class Noisy(System):
    """a design d whose cost carries a random load drawn from `seed`"""

    d: float = field(default=2.0)  # the design
    seed: int = field(default=0)  # which draw of the load
    sigma: float = field(default=0.5)  # how strongly the load acts

    @system_property
    def xi(self) -> float:
        """the load's draw: a standard normal, the same for the same seed"""
        return float(numpy.random.default_rng(self.seed).standard_normal())

    @system_property
    def y(self) -> float:
        """the cost at this draw: a quadratic about d = 3, plus the load"""
        return (self.d - 3.0) ** 2 + self.sigma * self.d * self.xi


def noisy(**kw) -> Noisy:
    return Noisy(**kw)


def best_design(s: Noisy, seeds) -> float:
    """the d that minimizes the cost summed over the draws `seeds`; kept on the system"""
    with s.solve(vars="d", obj="y") as pb:
        for seed in seeds:
            pb.eval(seed=seed)
    return s.d


if __name__ == "__main__":
    seeds = range(64)
    print(f"64 draws: d = {best_design(noisy(), seeds):.12f}")
    print(f"again:    d = {best_design(noisy(), seeds):.12f}  (the same draws, the same answer)")
    print(f"no load:  d = {best_design(noisy(sigma=0.0), seeds):.12f}")
