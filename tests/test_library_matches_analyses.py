"""The library and the analysis scripts hold the same definitions.

Every function and constant of the library that was taken from an analysis is compared, as a syntax tree, with the
definition inside the script it was taken from (tests/lifted_definitions.json says which). If one of the two is
edited, this test fails. Docstrings are left out of the comparison: where a script holds the definition inside
another function, the lines of its docstring are indented further, and nothing else differs.
"""
import ast
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIFTED = json.loads((ROOT / "tests" / "lifted_definitions.json").read_text(encoding="utf-8"))


def definitions(path):
    out = {}
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.FunctionDef):
            if ast.get_docstring(n) is not None:
                n = ast.FunctionDef(name=n.name, args=n.args, body=n.body[1:], decorator_list=n.decorator_list, returns=n.returns, type_params=getattr(n, "type_params", []))
            out.setdefault(n.name, []).append(ast.dump(n))
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out.setdefault(n.targets[0].id, []).append(ast.dump(n))
    return out


@pytest.mark.parametrize("module", sorted(LIFTED))
def test_module_equals_its_sources(module):
    mine = definitions(ROOT / module); cache = {}
    for name, script in LIFTED[module].items():
        theirs = cache.setdefault(script, definitions(ROOT / script))
        assert name in mine and name in theirs, (module, name, script)
        assert mine[name][0] in theirs[name], f"{module}: {name} differs from {script}"
