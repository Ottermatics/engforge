import unittest
import io
import tempfile

from engforge.configuration import forge
from engforge.tabulation import system_property
from engforge.components import Component
from engforge.system import System
from engforge.component_collections import ComponentIterator, ComponentDict
from engforge.problem_context import ProblemExec
import attr
import os
import numpy
import random

from pprint import pprint

# from engforge.logging import LoggingMixin, change_all_log_levels
# change_all_log_levels(10)


@forge
class TestConfig(System):
    attrs_prop: float = attr.ib(1.0)
    attrs_str: str = attr.ib("hey now")

    @system_property
    def test_one(self) -> int:
        return 1

    @system_property
    def test_two(self) -> float:
        return random.random()

    @system_property(label="three", desc="some words")
    def test_three(self) -> int:
        return 2

    @system_property(label="four", desc="would make sense")
    def test_four(self) -> float:
        return random.random()


class Test(unittest.TestCase):
    test_file_name = "test_dataframe_file"
    test_dir = "~/"

    def setUp(self):
        self.test_config = TestConfig(name="testconfig")

    #         self.test_dir = tempfile.mkdtemp()
    #
    #     def tearDown(self):
    #         contents_local = os.listdir(self.test_dir)
    #         for fil in contents_local:
    #             if self.test_file_name in fil:
    #                 rfil = os.path.join(self.test_dir, fil)

    def table(self, what) -> list:
        """`what` of each property in the class's table"""
        return [getattr(p, what) for p in type(self.test_config).system_properties_classdef().values()]

    def test_property_labels(self):
        ans = set(["four", "test_two", "test_one", "three", "converged", "run_id"])
        self.assertEqual(set(self.table("label")), ans)

    def test_property_types(self):
        ans = [int, float, int, float, int, int]
        self.assertEqual(self.table("return_type"), ans)

    def test_property_desc(self):
        ans = ["", "", "some words", "would make sense", "", ""]
        self.assertEqual(self.table("desc"), ans)

    def test_table_vals(self):
        values = [getattr(self.test_config, k) for k in type(self.test_config).system_properties_classdef()]
        for val in (1, 2):
            self.assertIn(val, [v for v in values if type(v) is int])

    def test_each_save_records_a_row_changed_or_not(self):
        with ProblemExec(self.test_config, {}) as px:
            px.save_data()
            self.assertEqual(px.result.dataframe.shape[0], 1)
            px.save_data()  # nothing changed: a row all the same
            self.assertEqual(px.result.dataframe.shape[0], 2)
            self.test_config.attrs_prop = 6 + self.test_config.attrs_prop
            px.save_data()
            self.assertEqual(px.result.dataframe["attrs_prop"].tolist(), [1.0, 1.0, 7.0])
            with self.assertRaises(TypeError):
                px.save_data(force=True)  # (a row takes no keyword: it is never data)

    def test_dataframe(self, iter=5):
        attr_in = {}
        with ProblemExec(self.test_config, {}) as root:
            for i in range(iter):
                with ProblemExec(self.test_config, {}) as px:
                    cur_val = self.test_config.attrs_prop
                    attr_in[i] = val = cur_val + i**2.0
                    self.test_config.attrs_prop = val
                    px.save_data()
                    px.exit_with_state()
                self.assertEqual(self.test_config.attrs_prop, val)  # kept
            root.exit_with_state()

        df = root.result.dataframe
        self.assertEqual(len(df.index), iter)
        # test_two and test_four are random draws; the deterministic values do not drift
        self.assertEqual(set(df["test_one"]), {1})
        self.assertEqual(set(df["test_three"]), {2})
        self.assertListEqual(list(df["attrs_prop"]), [attr_in[i] for i in range(iter)])


# Serialization (csv/excel/gsheets/db) is NOT core: it lives behind the
# Result/ResultExporter seam (see test_result_exporter.py) and in engforge-data.


@forge
class Static(System):
    attrs_prop: float = attr.ib(1.0)
    attrs_str: str = attr.ib("hey now")

    @system_property
    def test_one(self) -> int:
        return 1

    @system_property()
    def test_two(self) -> int:
        return 2


class TestStatic(unittest.TestCase):
    def setUp(self):
        self.test_config = Static()

    def test_static(self, num=10):
        with ProblemExec(self.test_config, {}) as root:
            for i in range(num):
                with ProblemExec(self.test_config, {}) as px:
                    px.save_data()
        df = root.result.dataframe
        self.assertEqual(len(df), num)  # a row at each save
        self.assertEqual(set(df["attrs_prop"]), {1.0})
        self.assertEqual(set(df["test_two"]), {2})

    def test_input(self, num=10):
        with ProblemExec(self.test_config, {}) as root:
            for i in range(num):
                with ProblemExec(self.test_config, {}) as px:
                    self.test_config.attrs_prop = i + self.test_config.attrs_prop
                    px.save_data()
                self.assertEqual(self.test_config.attrs_prop, 1.0)  # put back with the block
        df = root.result.dataframe
        self.assertEqual(df["attrs_prop"].tolist(), [1.0 + i for i in range(num)])
