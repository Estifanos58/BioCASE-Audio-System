import ast
import json
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_notebooks_compile_and_use_registered_options():
    tree = ast.parse((ROOT / "src/biocase_training/cli.py").read_text(encoding="utf8"))
    commands = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        command = None
        options = set()
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
                continue
            if dec.func.attr == "command" and dec.args and isinstance(dec.args[0], ast.Constant):
                command = dec.args[0].value
            if dec.func.attr == "option":
                options.update(a.value for a in dec.args if isinstance(a, ast.Constant)
                               and isinstance(a.value, str) and a.value.startswith("--"))
        if command:
            commands[command] = options
    # Historical notebooks share the old pinned revision. The local-only v2.1
    # wrapper has its own merged-commit and execution-guard tests.
    notebooks = sorted(p for p in (ROOT / "notebooks/kaggle").glob("*.ipynb")
                       if p.name != "08_v2_1_0_phase4_execution.ipynb")
    assert len(notebooks) == 8
    pins = set()
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding="utf8"))
        sources = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        for source in sources:
            parsed = ast.parse(source, filename=str(path))
            pins.update(re.findall(r'REPO_COMMIT = "([0-9a-f]{40})"', source))
            for call in (n for n in ast.walk(parsed) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Name) and n.func.id == "run_command"):
                args = shlex.split(ast.literal_eval(call.args[0]))
                assert args[:3] == ["python", "-m", "biocase_training"]
                assert args[3] in commands
                assert {a for a in args[4:] if a.startswith("--")} <= commands[args[3]]
        if path.name[:2] in {"01", "02", "03", "04", "05", "06"}:
            assert "configs/training/v2_xc_primary" in "\n".join(sources)
        if path.name.startswith("04"):
            assert "--baseline-suite" in "\n".join(sources)
            assert "--baseline-oof" not in "\n".join(sources)
        if path.name.startswith("07"):
            assert "--permit-file" in "\n".join(sources) and "--shared-lock-uri" in "\n".join(sources)
    assert len(pins) == 1
