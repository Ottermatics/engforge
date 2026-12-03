"""Import smoke tests: every core module must import with CORE deps only.

Deliberately imports nothing optional (no matplotlib/seaborn) — the point is to
catch a core module that grew an eager import of an extra.
"""

import unittest

import engforge


class ImportTest(unittest.TestCase):
    """We test the compilation of all included modules"""

    def test_import_analysis(self):
        import engforge.analysis

    def test_import_common(self):
        import engforge.common

    def test_import_components(self):
        import engforge.components

    def test_import_configuration(self):
        import engforge.configuration

    def test_import_locations(self):
        import engforge.locations

    def test_import_logging(self):
        import engforge.logging

    def test_import_plotting(self):
        # must import without matplotlib/seaborn installed (lazy viz loader)
        import engforge.attr_plotting

    def test_import_patterns(self):
        import engforge.patterns

    def test_import_tabulation(self):
        import engforge.tabulation

    # engforge.eng.* moved to the engforge-<domain> toolboxes (1.0 split);
    # their import-smoke tests now live in those repos' CI.


if __name__ == "__main__":
    print(("\n" * 10))
    unittest.main()
