"""The 1.0 Ready board: ``python -m engforge.test.ready.board``

Runs the tests of every example in examples/ready and prints one line each: READY, not ready (with
the reason its test gave today), or BROKEN (a test without the expected-failure marker failed)."""

import importlib
import pathlib
import pkgutil
import sys
import textwrap
import time
import unittest


def _last_line(trace: str) -> str:
    lines = [line.strip() for line in trace.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def run_module(name):
    """run one ready test module: (module, status, reason, seconds)"""
    module = importlib.import_module(f"engforge.test.ready.{name}")
    result = unittest.TestResult()
    start = time.perf_counter()
    unittest.defaultTestLoader.loadTestsFromModule(module).run(result)
    seconds = time.perf_counter() - start
    if result.errors or result.failures:
        status, reason = "BROKEN", _last_line((result.errors + result.failures)[0][1])
    elif result.unexpectedSuccesses:
        names = ", ".join(t._testMethodName for t in result.unexpectedSuccesses)
        status, reason = "READY", f"remove the expected-failure marker: {names}"
    elif result.expectedFailures:
        status, reason = "not ready", _last_line(result.expectedFailures[0][1])
    else:
        status, reason = "READY", ""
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
        if needs:
            stream.write(f"{'':<16} needs: {needs}\n")
        if reason:
            for line in textwrap.wrap(reason, 80):
                stream.write(f"{'':<16} {line}\n")
    stream.write(f"\n{ready} of {len(names)} ready\n")


if __name__ == "__main__":
    board()
