"""logging keeps no object alive: one logger per class, the object named in each record"""

import gc
import json
import logging
import os
import sys
import unittest
import weakref
from unittest import mock

from engforge import Component, forge, field
from engforge.logging import change_all_log_levels, LoggingMixin


@forge
class Plain(Component):
    x: float = field(default=1.0)


class Records(logging.Handler):
    def __init__(self):
        super().__init__(level=1)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class TestLogging(unittest.TestCase):
    def setUp(self):
        self.level = LoggingMixin.log_level

    def tearDown(self):
        change_all_log_levels(self.level)

    def test_an_unreferenced_object_is_collected(self):
        c = Plain()
        c.debug("x")
        c.info("y")
        c.warning("z")
        ref = weakref.ref(c)
        del c
        gc.collect()
        self.assertIsNone(ref())

    def test_a_record_names_the_object(self):
        c = Plain(name="named-thing")
        handler = Records()
        c.logger.addHandler(handler)
        try:
            c.warning("w")
        finally:
            c.logger.removeHandler(handler)
        self.assertEqual(handler.records[-1].name, c.identity.lower()[:24])
        self.assertIn("w", handler.records[-1].getMessage())

    def test_the_logger_registry_does_not_keep_an_object_logger(self):
        c = Plain()
        name = c.logger.name
        self.assertNotIn(name, logging.root.manager.loggerDict)

    def test_levels_change_for_objects_that_exist(self):
        c = Plain()
        c.info("a")
        change_all_log_levels(30)
        self.assertEqual(c.log_level, 30)
        handler = Records()
        c.logger.addHandler(handler)
        try:
            c.info("not shown")
            c.warning("shown")
        finally:
            c.logger.removeHandler(handler)
        self.assertEqual(len(handler.records), 1)
        self.assertNotIn("not shown", handler.records[0].getMessage())
        self.assertIn("shown", handler.records[0].getMessage())


class Posts:
    """stands in for `requests`: keeps what is posted"""

    def __init__(self):
        self.sent = []

    def post(self, url, data=None, headers=None):
        self.sent.append((url, json.loads(data)))


class TestSlack(unittest.TestCase):
    def test_a_critical_message_is_posted_to_the_slack_webhook_when_one_is_set(self):
        posts = Posts()
        env = {"FORGE_SLACK_LOG_WEBHOOK": "https://hooks.example/abc", "FORGE_HOSTNAME": "NODE7"}
        with mock.patch.dict(os.environ, env), mock.patch.dict(sys.modules, {"requests": posts}):
            Plain(name="pump").critical("pressure lost")
        self.assertEqual(len(posts.sent), 1)
        url, data = posts.sent[0]
        self.assertEqual(url, "https://hooks.example/abc")
        self.assertIn("NODE7", data["text"])
        self.assertIn("pressure lost", data["text"])

    def test_no_webhook_posts_nothing(self):
        posts = Posts()
        with mock.patch.dict(os.environ), mock.patch.dict(sys.modules, {"requests": posts}):
            os.environ.pop("FORGE_SLACK_LOG_WEBHOOK", None)
            Plain().critical("quiet")
        self.assertEqual(posts.sent, [])


def tearDownModule():
    """the classes of this module leave the registry: later tests see only their own"""
    from engforge.problem.graph import graph

    for cls in [c for c in graph.registry if c.__module__ == __name__]:
        graph.forget(cls)


if __name__ == "__main__":
    unittest.main()
