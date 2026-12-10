"""The 1.0 Ready board: ``python -m engforge.test.ready.board``

Runs the tests of every example in examples/ready and prints one line each: READY, partly ready
(some of its tests pass, or one was not run: a slow test runs with ENGFORGE_SLOW=1), not ready
(with the reason its test gave today), or BROKEN (a test without the expected-failure marker
failed, or the test module did not import)."""

import logging

logging.disable(logging.CRITICAL)  # the engine's chatter, and the tracebacks it logs, stay off

import contextlib
import importlib
import io
import pathlib
import pkgutil
import sys
import textwrap
import time
import traceback
import unittest


def _last_line(trace: str) -> str:
    lines = [line.strip() for line in trace.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def run_module(name):
    """run one ready test module, its output kept off the board: (module, status, reason, seconds)"""
    start = time.perf_counter()
    try:
        module = importlib.import_module(f"engforge.test.ready.{name}")
    except Exception:
        return None, "BROKEN", _last_line(traceback.format_exc()), time.perf_counter() - start
    result = unittest.TestResult()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        unittest.defaultTestLoader.loadTestsFromModule(module).run(result)
    seconds = time.perf_counter() - start
    not_run = "; ".join(f"{t._testMethodName} not run ({why})" for t, why in result.skipped)
    if result.errors or result.failures:
        status, reason = "BROKEN", _last_line((result.errors + result.failures)[0][1])
    elif result.unexpectedSuccesses:
        names = ", ".join(t._testMethodName for t in result.unexpectedSuccesses)
        status = "partly" if result.expectedFailures else "READY"
        reason = f"remove the expected-failure marker: {names}"
        if result.expectedFailures:
            reason += f"; still not: {_last_line(result.expectedFailures[0][1])}"
    elif result.expectedFailures:
        # some of its tests pass (their markers removed) and some do not yet
        passed = result.testsRun - len(result.expectedFailures) - len(result.skipped)
        status = "partly" if passed > 0 else "not ready"
        reason = _last_line(result.expectedFailures[0][1])
    else:
        status, reason = "READY", ""
    if not_run:  # a test that did not run does not count as passing
        if status == "READY":
            status = "partly"
        reason = f"{reason}; {not_run}" if reason else not_run
    return module, status, reason, seconds


def board(stream=sys.stdout):
    names = sorted(
        info.name
        for info in pkgutil.iter_modules([str(pathlib.Path(__file__).parent)])
        if info.name.startswith("test_")
    )
    ready = 0
    for name in names:
        module, status, reason, seconds = run_module(name)
        ready += status == "READY"
        example = getattr(module, "EXAMPLE", name[5:])
        stream.write(f"{example:<16} {status:<9} {seconds:6.1f} s  {getattr(module, 'PROBLEM', '')}\n")
        needs = getattr(module, "NEEDS", "")
        for line in textwrap.wrap(f"needs: {needs}", 80) if needs else ():
            stream.write(f"{'':<16} {line}\n")
        if reason:
            for line in textwrap.wrap(reason, 80):
                stream.write(f"{'':<16} {line}\n")
    stream.write(f"\n{ready} of {len(names)} ready\n")


if __name__ == "__main__":
    board()
