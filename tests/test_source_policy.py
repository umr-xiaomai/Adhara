"""Check first-party regex use in Python, web clients, shell runners and CI."""

import ast
from html.parser import HTMLParser
from pathlib import Path
import shlex

from tree_sitter import Language, Parser
import tree_sitter_javascript


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("neural", "scripts", "deploy", "tests", ".github")
FORBIDDEN = {"re", "regex", "re2", "sre_compile", "sre_parse", "pcre", "pcre2"}
COMMANDS = {"grep", "egrep", "pgrep", "pkill", "rg", "awk", "sed", "expr"}


def _python(text):
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            if any(name.split(".")[0] in FORBIDDEN for name in modules):
                yield node.lineno
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        if name in {"assertRegex", "assertNotRegex", "assertRaisesRegex", "assertWarnsRegex"}:
            yield node.lineno
        if name in {"Field", "StringConstraints", "Query", "Path", "constr", "raises", "warns"}:
            if any(kw.arg in {"match", "regex", "pattern"} for kw in node.keywords):
                yield node.lineno
        arg = node.args[0] if node.args else None
        if name in {"__import__", "import_module"} and isinstance(arg, ast.Constant) and arg.value in FORBIDDEN:
            yield node.lineno
        if name in {"Popen", "run", "check_output", "check_call", "call", "system"}:
            if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts:
                arg = arg.elts[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and list(_shell(arg.value)):
                yield node.lineno


def _shell(text):
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            parts = shlex.split(line, comments=True)
        except ValueError:
            parts = line.split()
        for part in parts:
            if "=~" in part or part.lstrip("$(").rsplit("/", 1)[-1] in COMMANDS:
                yield i
                break


class _Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []
        self.in_script = False

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.in_script = True
        for key, value in attrs:
            if key == "pattern":
                raise AssertionError("HTML pattern constraint")
            if key.startswith("on") and value:
                self.sources.append(value)

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False

    def handle_data(self, text):
        if self.in_script:
            self.sources.append(text)


def _js(source):
    parser = Parser(Language(tree_sitter_javascript.language()))
    root = parser.parse(source.encode()).root_node
    assert not root.has_error, "invalid JavaScript"
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "regex" or (
            node.type in ("identifier", "property_identifier")
            and node.text in {b"RegExp", b"match", b"matchAll", b"search"}
        ):
            yield node.start_point.row + 1
        stack.extend(node.named_children)


def test_first_party_sources():
    errors = []
    paths = [*ROOT.glob("*"), *(p for folder in SOURCES for p in (ROOT / folder).rglob("*"))]
    for path in paths:
        if not path.is_file() or path.suffix not in {".py", ".sh", ".yml", ".yaml", ".html", ".js", ".mjs"}:
            continue
        source = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            violations = list(_python(source))
        elif path.suffix == ".html":
            html = _Scripts()
            html.feed(source)
            violations = [n for script in html.sources for n in _js(script)]
        elif path.suffix in {".js", ".mjs"}:
            violations = list(_js(source))
        else:
            violations = list(_shell(source))
        if violations:
            errors.append((str(path.relative_to(ROOT)), violations))
    assert not errors, errors
