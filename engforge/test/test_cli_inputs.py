"""Contract tests for JSON input sets (engforge/inputs.py loaders)."""

import json
import os
import tempfile
import unittest

from engforge.problem import IllegalArgument
from engforge.inputs import (
    load_input_sets,
    parse_cli_value,
    parse_set_overrides,
)


def write_json(doc) -> str:
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fp:
        json.dump(doc, fp)
    return path


class TestLoadInputSets(unittest.TestCase):
    def test_flat_document(self):
        path = write_json({"a": [1, 2], "comp.y": 3.0})
        sets = load_input_sets(path)
        self.assertEqual(sets["inputs"], {"a": [1, 2], "comp.y": 3.0})
        self.assertEqual(sets["settings"], {})
        self.assertIsNone(sets["sequence"])

    def test_sectioned_document(self):
        path = write_json(
            {
                "inputs": {"a": [1, 2]},
                "settings": {"combos": "fit"},
                "sequence": [{"comp.y": 5.0}],
            }
        )
        sets = load_input_sets(path)
        self.assertEqual(sets["inputs"], {"a": [1, 2]})
        self.assertEqual(sets["settings"], {"combos": "fit"})
        self.assertEqual(sets["sequence"], [{"comp.y": 5.0}])

    def test_unknown_section_fails_loudly(self):
        path = write_json({"inputs": {"a": 1}, "setings": {}})  # typo'd section
        with self.assertRaises(IllegalArgument):
            load_input_sets(path)

    def test_group_rows_ride_as_lists(self):
        path = write_json({"a,comp.y": [[1, 2], [3, 4]]})
        sets = load_input_sets(path)
        self.assertEqual(sets["inputs"]["a,comp.y"], [[1, 2], [3, 4]])


class TestCliValueParsing(unittest.TestCase):
    def test_values(self):
        self.assertEqual(parse_cli_value("2"), 2)
        self.assertEqual(parse_cli_value("2.5"), 2.5)
        self.assertEqual(parse_cli_value("[1,2]"), [1, 2])
        self.assertEqual(parse_cli_value("true"), True)
        self.assertEqual(parse_cli_value("hello"), "hello")  # bare string

    def test_set_overrides(self):
        out = parse_set_overrides(["a=5", "comp.y=[1,2]", "mode=fast"])
        self.assertEqual(out, {"a": 5, "comp.y": [1, 2], "mode": "fast"})

    def test_set_requires_equals(self):
        with self.assertRaises(IllegalArgument):
            parse_set_overrides(["a"])


if __name__ == "__main__":
    unittest.main()
