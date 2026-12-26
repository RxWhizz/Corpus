"""The commands and links that the guides give to people and assistants must work."""

import re
import shlex
from pathlib import Path

import pytest

from corpus.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ["README.md", "AGENTS.md", "docs/agent-integration.md", "docs/mcp.md", "docs/cli.md", "docs/api.md",
          "docs/releasing.md", "Examples/agent_integration/README.md"]


def _commands(text):
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            if line.startswith("corpus ") and "--help" not in line:
                yield line


@pytest.mark.parametrize("guide", GUIDES)
def test_commands_are_valid(guide):
    parser = build_parser()
    for line in _commands((ROOT / guide).read_text(encoding="utf-8")):
        parser.parse_args(shlex.split(line, comments=True)[1:])  # exits if an option does not exist


def test_the_command_guide_has_examples():
    assert len(list(_commands((ROOT / "docs/cli.md").read_text(encoding="utf-8")))) >= 6


@pytest.mark.parametrize("guide", GUIDES)
def test_links_lead_to_files(guide):
    path = ROOT / guide
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", path.read_text(encoding="utf-8")):
        if not re.match(r"[a-z]+:", target):
            assert (path.parent / target).exists(), target


def test_llms_txt_lists_existing_files():
    for target in re.findall(r"blob/main/([^)]+)\)", (ROOT / "llms.txt").read_text(encoding="utf-8")):
        assert (ROOT / target).exists(), target


def test_documented_options_exist():
    from corpus.batch import MANIFEST_COLUMNS
    from corpus.runs import FORMATS
    from corpus.schemas import AnalysisOptions

    api_guide = (ROOT / "docs/api.md").read_text(encoding="utf-8")
    for name in AnalysisOptions.__dataclass_fields__:
        assert f"`{name}`" in api_guide, name
    command_guide = (ROOT / "docs/cli.md").read_text(encoding="utf-8")
    for name in MANIFEST_COLUMNS:
        assert f"`{name}`" in command_guide, name
    for name in FORMATS:
        assert name in api_guide, name
