"""Import smoke tests: every core module must import with CORE deps only.

Deliberately imports nothing optional (no matplotlib/seaborn) — the point is to
catch a core module that grew an eager import of an extra.
"""

import subprocess
import sys
import unittest

import engforge


class ImportTest(unittest.TestCase):
    """We test the compilation of all included modules"""

    def test_import_components(self):
        import engforge.components

    def test_import_configuration(self):
        import engforge.configuration

    def test_import_logging(self):
        import engforge.logging

    def test_import_tabulation(self):
        import engforge.tabulation

    def test_the_problem_package_is_the_iteration_control(self):
        from engforge.problem import IllegalArgument, Problem, Scope  # noqa: F401

        with self.assertRaises(ModuleNotFoundError):
            import engforge.problem_context  # noqa: F401

    def test_import_needs_no_package_the_core_does_not_declare(self):
        # (the core imports none of these; plots are engforge-data's)
        for package in ("requests", "pyee", "deepdiff", "matplotlib", "seaborn"):
            code = f"import sys; sys.modules[{package!r}] = None; import engforge"
            done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, f"{package}: {done.stderr[-300:]}")


if __name__ == "__main__":
    print(("\n" * 10))
    unittest.main()
