"""helpers for the ready tests: load an example from examples/ready, and take the classes the examples
registered out of the problem graph when a test module is done (its goal-interface declarations
must not stay in the registry for the tests that run after it)"""

import importlib.util
import os
import pathlib
import sys

#: a ready test that takes minutes runs only when ENGFORGE_SLOW=1 (the board says it did not run)
SLOW = os.environ.get("ENGFORGE_SLOW") == "1"

READY = pathlib.Path(__file__).resolve().parents[3] / "examples" / "ready"
PREFIX = "ready_examples."


def load(name):
    """import examples/ready/<name>.py afresh: its classes are defined again"""
    spec = importlib.util.spec_from_file_location(PREFIX + name, READY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def forget_examples():
    """take every class an example registered out of the problem graph"""
    from engforge.problem_graph import graph

    for cls in [c for c in graph.registry if c.__module__.startswith(PREFIX)]:
        graph.forget(cls)
    for name in [n for n in sys.modules if n.startswith(PREFIX)]:
        del sys.modules[name]
