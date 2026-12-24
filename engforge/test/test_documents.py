"""The documents' code runs. The python blocks of a document are one script, run in order: a block uses
what the blocks before it made. A line whose comment says ``# -> value`` gives that value."""

import ast
import logging
import os
import pathlib
import re
import sys
import tempfile
import types
import unittest
import warnings

import engforge

ROOT = pathlib.Path(engforge.__file__).parents[1]
SAID = re.compile(r"#\s*->\s*(.+?)\s*$")
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def as_script(text):
    """the python blocks of a document, each at its own lines and moved to the left edge, the rest blank"""
    out, margin, language = [], 0, None
    for line in text.splitlines():
        fence = re.match(r"(\s*)```(\w*)", line)
        if fence:
            language = (fence[2] or "text") if language is None else None
            margin = len(fence[1])
        out.append("" if fence or language != "python" else line[margin:])
    return "\n".join(out) + "\n"


def close(value, said):
    """`value` is what the text `said` shows of it: a number to the digits shown"""
    if isinstance(value, (list, tuple)):
        items = ast.parse(said, mode="eval").body.elts
        return len(items) == len(value) and all(close(v, ast.unparse(i)) for v, i in zip(value, items))
    if isinstance(value, (bool, str, dict, set, type(None))):
        return value == ast.literal_eval(said)
    digits = len(said.partition(".")[2]) if "e" not in said else 12
    return abs(float(value) - float(said)) <= 0.5000001 * 10.0**-digits


def run_document(path, folder):
    """run a document's blocks, as a module of its own name in `folder`; the values it states, checked"""
    name = path.stem.lower()
    file = os.path.join(folder, f"{name}.py")
    source = as_script(path.read_text(encoding="utf8"))
    with open(file, "w", encoding="utf8") as f:
        f.write(source)
    lines, tree = source.splitlines(), ast.parse(source, file)
    wrong, stated = [], []

    def says(value, text, line):
        stated.append(line)
        if not close(value, text):
            wrong.append(f"{path.name}:{line}: {lines[line - 1].strip()}, and it gives {value!r}")

    for node in ast.walk(tree):
        said = SAID.search(lines[node.end_lineno - 1]) if isinstance(node, ast.Expr) else None
        if said:
            args = [node.value, ast.Constant(said[1]), ast.Constant(node.end_lineno)]
            node.value = ast.Call(ast.Name("__says__", ast.Load()), args, [])
    module = types.ModuleType(name)
    module.__says__ = says
    before = os.getcwd()
    sys.modules[name] = module  # (a class looks its module up)
    os.chdir(folder)  # (what a block writes goes there)
    try:
        exec(compile(ast.fix_missing_locations(tree), file, "exec"), module.__dict__)
    finally:
        os.chdir(before)
        del sys.modules[name]
    return wrong, stated


@unittest.skipUnless((ROOT / "docs" / "GUIDE.md").exists(), "the documents are not installed with the package")
class TestTheDocuments(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def runs(self, path):
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wrong, stated = run_document(ROOT / path, folder)
        self.assertEqual(wrong, [])
        self.assertGreater(len(stated), 0)
        self.assertEqual([str(w.message) for w in caught], [])

    def test_the_readme(self):
        self.runs("README.md")

    def test_the_guide(self):
        self.runs("docs/GUIDE.md")

    def test_a_wrong_value_is_told(self):
        code = ["x = 1.25", "x  # -> 1.25", "x  # -> 1.2", "x  # -> 1.1", "[x, 2]  # -> [1.25, 3]", "x > 1  # -> True"]
        with tempfile.TemporaryDirectory() as folder:
            page = pathlib.Path(folder) / "page.md"
            page.write_text("\n".join(["text", "", "  ```python", *("  " + line for line in code), "  ```", ""]))
            wrong, stated = run_document(page, folder)
        self.assertEqual(sorted(stated), [5, 6, 7, 8, 9])
        self.assertEqual([told.split(":")[1] for told in wrong], ["7", "8"])

    def test_the_links_lead_to_files(self):
        dead = []
        for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
            for link in LINK.findall(path.read_text(encoding="utf8")):
                if "://" not in link and not (path.parent / link).exists():
                    dead.append(f"{path.name}: {link}")
        self.assertEqual(dead, [])
