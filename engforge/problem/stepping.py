"""The repeat scope: a problem stepped in its block (``while proc.next(): ...``, or ``for i, state in
proc``). Its points run on a greenlet of their own (`_Stepping`, `_run_stepped`), each step handed over
as a `Step`; what opened the problem is checked before the first step (`_check_opener`: no generator or
coroutine, the innermost with), and a problem left open past its block is found and put back
(`_left_open`, `_left_open_around`, `_put_back_refused`). The problem's own functions take it first and
are called through this module (``stepping._next(problem)``)."""

import dis
import functools
import inspect
import sys
import threading
import weakref
from collections import namedtuple

from greenlet import getcurrent, greenlet, GreenletExit

from engforge import configuration
from engforge.problem import checks, drivers, settle
from engforge.problem.graph import graph
from engforge.problem.options import IllegalArgument


def _next(problem):
    """step the problem in its own block: ``with system.search(...) as proc: while
    proc.next(): ...`` (or ``for i, state in proc: ...``). The next `Step`, ``(i, state)``, where the
    loop body runs with the problem open at the step's state (a candidate of a solve or a search
    and its answer, an eval point, an output time of a transient: `final` says which); None when
    it has no step left: it is then at its end state, open until its block ends. A problem the
    body runs is a result of the step, read by the problem's expressions by its label
    (``name=``), keyed in the record by the step's number `i`.

    Refused on a problem that is not open (no ``with``, after its block), on a child (whose block
    lays out what its parent runs), after it gave None (a problem is stepped once in its block),
    from another thread, from its own step code, and while a problem or a block opened at its
    step is still open. The first call checks the code that opened the problem (`_check_opener`):
    it must be running, below this call, and not a generator or a coroutine. Later calls are not
    checked: a problem a wrapper left open past its block is caught when another problem opens
    once that code has returned (`_left_open_around`)."""
    problem._used = True
    stepping = problem._stepping
    if stepping is None:
        if problem._parent is not None and not problem._running:
            raise IllegalArgument(
                f"{problem!r} is a child: its parent runs it at each of its own steps, and its block "
                f"lays out what it runs at its steps. A problem stepped by a loop is opened itself, "
                f"in the parent's loop body: while parent.next(): with system.{problem.verb}(..., "
                f"name=...) as proc: while proc.next(): ..."
            )
        if not problem._is_open:
            raise IllegalArgument(
                f"{problem!r} is not open: a problem is stepped in its own with block, "
                f"with system.{problem.verb}(...) as proc: while proc.next(): ... (the block's end "
                f"is where a loop left early is caught)"
            )
        if problem._stepped:
            raise IllegalArgument(
                f"{problem!r} ran its points in this block (a call, proc()): it is stepped once in "
                f"its block, before anything else runs its points"
            )
        _check_opener(problem)
        checks._check_dt(problem, problem._open, stepped=True)
        stepping = problem._stepping = _Stepping(problem)
    return stepping.next()

def _check_opener(problem):
    """the check of the first step: the with statement that opened the problem (`__enter__`: the
    frame whose current instruction entered a with block) runs below this call, in this thread,
    and is no generator or coroutine, so the block cannot be suspended while the problem is at a
    step and its end (`__exit__`) is where the loop ends. The with's frame is found at once where
    the code asking for the step is that frame, by a walk up otherwise (a helper, a progress bar,
    a class wrapping the problem that steps it in its ``__enter__``). Refused otherwise, naming the
    fix: the problem is put back and closed there (`_put_back_refused`), so nothing is left open."""
    opener = problem.__dict__.get("_opener")
    caller = sys._getframe(3)  # (below `_next`, `_Next.__call__`)
    code = opener[0].f_code if opener is not None else None
    why = None
    if opener is None:
        why = (
            f"{problem!r} was opened by no with statement (an ExitStack, __enter__ called by hand), so no "
            f"block ends its loop. Open it with a with in the code that steps it: with "
            f"system.{problem.verb}(...) as proc: while proc.next(): ..."
        )
    elif opener[1] != threading.get_ident():
        why = (
            f"{problem!r} was opened in another thread: engforge problems are process-wide, a loop "
            f"is stepped in the thread whose with opened its problem"
        )
    elif code.co_flags & _PASSING:
        if code.co_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR) and code.co_name == "<module>":
            why = (
                f"{problem!r} was opened in a cell that runs as a coroutine (it has an await): a "
                f"coroutine can be suspended at an await while the problem is at a step. Step it in "
                f"a cell with no await (move the await to a cell of its own)"
            )
        elif code.co_flags & inspect.CO_COROUTINE:
            why = (
                f"{problem!r} was opened in a coroutine (async def {code.co_name}), which can be "
                f"suspended at an await while the problem is at a step (what other code does "
                f"meanwhile would run inside the step). Step it in a plain def, called from the "
                f"coroutine: def {code.co_name}(...): with system.{problem.verb}(...) as proc: while "
                f"proc.next(): ..."
            )
        else:
            why = (
                f"{problem!r} was opened in a generator or a coroutine ({code.co_name}: a "
                f"contextmanager, a fixture that yields it, an async function), which can be "
                f"suspended while the problem is at a step (what other code does meanwhile would "
                f"run inside the step). Open it with a with in the code that steps it, and call "
                f"what you would yield from the loop body"
            )
    elif caller is not opener[0] and not _running((opener[0],), caller):
        why = (
            f"{_left_open(problem, 'which is not running here')}. A problem is stepped by the code its "
            f"with's block runs: with system.{problem.verb}(...) as proc: while proc.next(): ... (a class "
            f"wrapping it returns self.p.__exit__(*exc) from its own __exit__)"
        )
    del caller
    if why is not None:
        error = IllegalArgument(why)
        if getattr(problem._open, "_thread", None) == threading.get_ident():  # (not another thread's)
            _put_back_refused(problem, error)
        raise error

def _left_open(problem, how) -> str:
    """what a problem is whose with's code is not running where it is stepped, or has returned with
    the problem open (`how`: `_check_opener`, `_left_open_around`), and what became of it"""
    import os

    frame, _, line = problem._opener
    code = frame.f_code
    at = f"the with in {code.co_name} ({os.path.basename(code.co_filename)}:{line})"
    return (
        f"{problem!r} was opened by {at}, {how} (a class wrapping the problem whose __exit__ does not "
        f"end it leaves it open past its block): it was put back, and has no answer"
    )

def _put_back_refused(problem, error):
    """a step refused, or a problem its block left open (`_check_opener`, `_left_open_around`): the
    problem is put back and closed here, as a loop left at a step is (`__exit__` with `error`), so
    nothing is left open whatever runs next; the end of its block, if it comes, finds it closed"""
    problem._refused_step = True  # (its block's end runs nothing)
    if problem._open is None:
        return
    try:
        problem.__exit__(type(error), error, error.__traceback__)
    except BaseException as again:
        if again is not error:
            raise error from again

def _run_stepped(problem, loop):
    """run the points of the problem (open in its block) on the greenlet of its loop (`loop`, a
    weak reference to it): each step pauses for the loop body"""
    root = problem._open
    root._stepping, root._paused = loop, None
    try:
        return drivers._points(problem)
    except GreenletExit:
        problem._outcome = "left"  # its loop was left: its points did not run to the end
        raise
    finally:
        root._stepping, root._paused = None, None

def _refuse_before_the_steps(problem):
    """a problem that puts back what it does, opened by the block of a problem around it (one
    that answers for its system) before that one's steps run, from the block's code (not a
    procedure): nothing it does reaches the steps, and it runs once. Refused, naming the ways
    to say what is meant."""
    if not problem._revert or not graph.membership or settle._running_procedures:
        return
    u = problem.system.__dict__.get("_uid")
    around = graph.membership.get(u, ()) if u is not None else ()
    outer = around[-1] if around else None
    block = getattr(outer, "_problem", None)
    if (
        block is None
        or block._open is not outer
        or block._stepped
        or outer._at_points
        or outer._refreshing
    ):
        return
    raise IllegalArgument(
        f"{problem!r} runs once here, in the block of {block!r} before its steps, and puts back "
        f"what it does (revert=True): nothing of it reaches the steps. To run it at every step, "
        f"run it in the loop (while proc.next(): system.{problem.verb}(..., name=...)()) or lay "
        f"it out as a child, without the call (proc.{problem.verb}(..., name=...)); for a warm "
        f"start (the steps begin from the state it ends at, and do not run it again), keep it "
        f"(revert=False); to run it on its own, run it before the with block. Where this code is "
        f"past that block, a class wrapping {block!r} left it open: its __exit__ ends it (return "
        f"self.p.__exit__(*exc) from the wrapper's __exit__)"
    )


def _paused_at_step():
    """the run paused at a step whose loop body runs now: the innermost open problem, its loop paused
    there (`_Stepping.paused`), and this code not its step code. None otherwise."""
    ops = graph.open_problems
    if not ops:
        return None
    inner = ops[-1]
    loop = inner._stepping() if inner._stepping is not None else None
    if loop is None or not loop.paused or loop._runner is getcurrent():
        return None
    return inner


class Step(namedtuple("Step", "i state")):
    """a step the loop hands over (``proc.next()``): its number `i`, from 0 in its run (a candidate's,
    an eval point's, an output time's), the key of what runs at it in the record; and its `state`,
    read-only: the point's inputs, the unknowns at the step (a solve, a search) and the time (a
    march). Truthy; it unpacks: ``i, state = step``"""

    __slots__ = ()


class _Next:
    """``proc.next``: called, it steps the problem (`_next`); it has no truth value, so
    ``while proc.next:`` (the call forgotten) is refused rather than looping at the block's state"""

    __slots__ = ("problem",)

    def __init__(self, problem):
        self.problem = problem

    def __call__(self):
        return _next(self.problem)

    def __bool__(self):
        raise IllegalArgument(
            f"proc.next of {self.problem!r} is the step, called: while proc.next(): ... (without the "
            f"call it is always there, and the loop would run at the block's state)"
        )

    def __repr__(self):
        return f"<proc.next of {self.problem!r}>"


class _Stepping:
    """the loop stepping a problem in its block (`Problem.next`). The problem's points run on a
    greenlet of their own (in this thread) and pause at each step for the loop body, going on when
    the body asks for the next step. Only the innermost open problem is stepped: a problem or a
    block the body opens closes before its loop asks for another step. It lives as long as its
    block: the block's end leaves a problem still at a step (`Problem.__exit__`)."""

    def __init__(self, problem):
        self.problem = problem
        self._runner = None  # the greenlet the points run on, from the first step
        self._thread = None  # the thread it runs in
        self.paused = False  # at a step: the loop body runs
        self.final = None  # the step it is paused at is one the problem records
        self.stopping = False  # `stop` was called: the run ends after the point it is at
        # a solve or a search stopped at a candidate: its answer step (at the best point it tried,
        # where the body runs once) is still to come
        self.answer_due = False
        self.finishing = False  # its block ended with the run stopped: it goes on without the body
        self.over = False  # it gave None: no next step

    def __repr__(self):
        return f"<the loop stepping {self.problem!r}>"

    def next(self):
        problem = self.problem
        if self.over:
            how = "proc.stop() ended it" if self.stopping else "proc.next() gave None"
            raise IllegalArgument(
                f"{problem!r} has no step left ({how}): a problem is stepped once in its block; open "
                f"it again (a new with block) for another run (a wrapper over its steps stops at None: "
                f"iter(proc.next, None))"
            )
        refusal = self._refusal()
        if refusal is not None:
            raise refusal
        if self._runner is None:
            self._runner = greenlet(functools.partial(_run_stepped, problem))
            self._thread = threading.get_ident()
            given = (weakref.ref(self),)
        else:
            given = ()
        runner = self._runner
        runner.parent = getcurrent()  # a step, the end and an error come back here
        self.paused = False
        try:
            got = runner.switch(*given)
        except StopIteration as error:  # the problem's own: an error of the loop (as PEP 479's)
            self.over = True
            raise RuntimeError(f"{problem!r} raised StopIteration") from error
        except BaseException:
            self.over = True
            raise
        if runner.dead:  # the points ran to their end (or to the end `stop` gave them)
            self.over = True
            return None
        final, number, state = got
        self.paused, self.final = True, bool(final)
        if self.final:  # (a stopped solve's answer step, once it is here, is not to come)
            self.answer_due = False
        return Step(number, state)

    def finish(self):
        """the block ended with the run stopped at the step it is at (an eval point, an output time,
        a solve's answer step): it goes on from there to its end, and no step pauses again"""
        if self.paused and not self.over:
            self.finishing = True
            self.next()

    def _refusal(self):
        """why the loop cannot step its problem now (an IllegalArgument), or None"""
        runner = self._runner
        if runner is not None and getcurrent() is runner:
            return IllegalArgument(
                f"the step code of {self.problem!r} asks its own loop for the next step: a loop is "
                f"stepped by the block that opened its problem"
            )
        if self._thread is not None and threading.get_ident() != self._thread:
            return IllegalArgument(
                "engforge problems are process-wide: a loop is stepped in the thread that runs it"
            )
        root = self.problem._open
        if root is None or root not in graph.open_problems:
            return IllegalArgument(
                f"{self.problem!r} was closed by a problem around it that closed first: its loop "
                f"has no next step"
            )
        if runner is not None:
            logs = configuration._open_logs()
            if not graph.active or graph.active[-1] is not root or (
                logs and logs[-1] is not root._paused
            ):
                return IllegalArgument(_not_innermost(self.problem, root))
        return None

    def stop(self, revert=None):
        """`Problem.stop`: the run ends after the point the loop is paused at (an eval point, an
        output time; a solve's or a search's point after its answer step, so at a candidate it tries
        no more of them: its answer step is due). What state the problem leaves (`revert`, None: its
        own options) is its root's to say at the block's end."""
        refusal = self._refusal()
        if refusal is not None:
            raise refusal
        if self.problem.verb in ("solve", "search") and not self.final:
            self.answer_due = True  # (no more candidates: the next step is its answer, at its best)
        self.stopping = True
        root = self.problem._open
        if revert is None and root._stop is not None:
            revert = root._stop[0]  # (stopped again, at its answer step: what it said first holds)
        root._stop = (revert,)  # (read by the drivers: the run ends after this point)
        if revert is not None:
            root.revert = bool(revert)

    def leave(self):
        """the problem goes back from the step it is paused at: GreenletExit there unwinds the step,
        the point and the points, each putting back what it changed, and its greenlet ends"""
        runner = self._runner
        self.paused = False
        if runner is None or runner.dead:
            return
        ops = graph.open_problems
        root = self.problem._open
        if root in ops:
            for inner in reversed(ops[ops.index(root) + 1 :]):
                loop = inner._stepping() if inner._stepping is not None else None
                if loop is not None and loop is not self:
                    loop.leave()  # (a loop paused inside its step: left first)
        runner.parent = getcurrent()
        runner.throw()  # GreenletExit at the step: the problem unwinds and puts back


def _not_innermost(problem, root) -> str:
    """the refusal of a step of `problem` (its run `root`) while a problem or a block opened at its
    step is still open: the innermost problem open inside it is named, and where its loop has ended
    or its with's code has returned, a class wrapping it may not end it"""
    ops = graph.open_problems
    inner = getattr(ops[-1], "_problem", None) if ops and ops[-1] is not root and root in ops else None
    said = f"{problem!r} is not the innermost open problem"
    if inner is None:
        return (
            f"{said}: a block opened at its step is still open. Only the innermost open problem is "
            f"stepped: end the inner block first, then step this one after it"
        )
    loop, opener = inner._stepping, inner._opener
    if opener is not None and not opener[0].f_code.co_flags & _PASSING and not _running((opener[0],), sys._getframe(1)):
        why = f"{inner!r}, opened at its step, is still open after the code of its with returned"
    elif loop is not None and loop.over:
        why = f"{inner!r}, opened at its step, is still open after its loop ended (proc.next() gave None)"
    else:
        return (
            f"{said}: {inner!r}, opened at its step, is still open. Only the innermost open problem is "
            f"stepped: end the inner one first (its loop to its end, or inner.stop() in its body), then "
            f"this one, after the inner block"
        )
    return (
        f"{said}: {why}. Its block ends it: step this one after the inner block, and where a class "
        f"wraps the inner problem, its __exit__ ends it (return self.p.__exit__(*exc) from the "
        f"wrapper's __exit__)"
    )


#: the code of a generator or a coroutine: a block in one can be suspended at a step (`Problem.next`)
_PASSING = (
    inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
    | inspect.CO_ITERABLE_COROUTINE
)


#: the instructions that enter a with statement's block, calling its ``__enter__`` (SETUP_WITH on
#: Python 3.9 and 3.10, BEFORE_WITH from 3.11; the async forms)
_WITH_ENTRY = frozenset(
    dis.opmap[n]
    for n in ("SETUP_WITH", "BEFORE_WITH", "SETUP_ASYNC_WITH", "BEFORE_ASYNC_WITH")
    if dis.opmap.get(n, 256) < 256  # (a pseudo-instruction of the compiler is never in the code)
)


def _with_frame(frame):
    """walking up from `frame`, the first frame whose current instruction enters a with block: the
    with statement whose ``__enter__`` chain runs now. None where none does (an ExitStack, an
    ``__enter__`` called by hand)"""
    while frame is not None:
        code, at = frame.f_code, frame.f_lasti
        if 0 <= at < len(code.co_code) and code.co_code[at] in _WITH_ENTRY:
            return frame
        frame = frame.f_back
    return None


def _running(targets, frame) -> set:
    """those of the frames `targets` that run now: on the stack from `frame` up, on through the
    greenlets the current one runs under (a loop's points run on a greenlet of their own, whose parent
    is the code that asked for the step), and on the greenlets of the loops paused at a step. Frames
    are compared as objects: a frame held after it returned is not another that has its address"""
    left, found = set(targets), set()

    def walk(at):
        while at is not None and left:
            if at in left:
                left.discard(at)
                found.add(at)
            at = at.f_back

    walk(frame)
    current = getcurrent()
    greenlet = current.parent
    while left and greenlet is not None:
        walk(greenlet.gr_frame)
        greenlet = greenlet.parent
    for root in list(graph.open_problems) if left else ():  # (a loop's points, paused at a step)
        runner = getattr(getattr(getattr(root, "_problem", None), "_stepping", None), "_runner", None)
        if runner is not None and runner is not current and not runner.dead:
            walk(runner.gr_frame)
    return found


def _left_open_around():
    """the outermost open problem of this thread whose with's code has returned with it open (a class
    wrapping it whose ``__exit__`` does not end the problem), whether or not its loop ran: the with's
    frame, held while the problem is open, runs nowhere (`_running`). Not judged: a problem no with
    opened (refused at its first step), one whose with a generator or a coroutine runs (suspended
    there, it has not returned), one of another thread. A with's code that is past its block and has
    not returned leaves the problem open until it does"""
    thread = threading.get_ident()
    judged = []
    for root in graph.open_problems:
        problem = getattr(root, "_problem", None)
        opener = problem.__dict__.get("_opener") if problem is not None else None
        if opener is None or opener[1] != thread or problem._open is not root:
            continue
        if not opener[0].f_code.co_flags & _PASSING:
            judged.append((problem, opener[0]))
    if not judged:
        return None
    running = _running([frame for _, frame in judged], sys._getframe(1))
    return next((problem for problem, frame in judged if frame not in running), None)
