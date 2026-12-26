"""The agent workflow script runs inside a tool that allows top-level ``await``.

It is not a regular module, so CI leaves it out of ``compileall``. This keeps its
syntax checked under the rule it is really run with.
"""

import ast
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "training" / "orchestrate_prelabel_workflow.py"


def test_workflow_script_is_valid_with_top_level_await():
    compile(SCRIPT.read_text(encoding="utf-8"), str(SCRIPT), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
