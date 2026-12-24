"""Iteration control: what a verb builds (`Problem`, in `problem`) and the scopes that run it on the live
objects (`Scope`, in `scope`: a run, or a block of it). A run takes its options (`options`), compiles
the problem's references and selection (`compiled`: its `plan`), brings the system up to date with one
pass of its signals and procedures and settles it (`settle`), writes an x and runs a step (`kernel`),
and is driven through its points, a solve or a march (`drivers`). A problem stepped in its block
(``while p.next():``) runs its points on a loop of its own (`stepping`); what a problem checks of its
children, its expressions, `dt`, transients and the inputs a reverting child put back is `checks`. The
classes, the objects and the problems open on them are mapped on one graph (`graph`)."""

from engforge.problem.options import IllegalArgument, ProblemWarning, RunError
from engforge.problem.problem import Problem
from engforge.problem.scope import Scope

__all__ = ["IllegalArgument", "Problem", "ProblemWarning", "RunError", "Scope"]
