"""The pip package must stay in step with the application's requirements."""

import importlib
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # Python 3.11+

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_dependencies_match_requirements(pyproject):
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirements = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    assert set(pyproject["project"]["dependencies"]) <= requirements


def test_entry_points_resolve(pyproject):
    for target in pyproject["project"]["scripts"].values():
        module, function = target.split(":")
        assert callable(getattr(importlib.import_module(module), function))


def test_cli_reports_corpus_errors_as_json(monkeypatch, capsys):
    import measurement_modes
    from corpus.errors import CorpusError

    def broken():
        raise CorpusError("no scale")

    monkeypatch.setattr(measurement_modes, "main", broken)
    with pytest.raises(SystemExit) as exit_info:
        measurement_modes.cli()
    assert exit_info.value.code == 1
    assert '"no scale"' in capsys.readouterr().out


def test_every_file_states_the_same_version():
    import json

    import corpus

    package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "package-lock.json").read_text(encoding="utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    versions = {package["version"], lock["version"], lock["packages"][""]["version"], zenodo["version"]}
    assert versions == {corpus.__version__}
    assert f"\nversion: {corpus.__version__}\n" in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"## [{corpus.__version__}]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_example_client_configurations_are_valid():
    import json

    for path in (ROOT / "Examples" / "agent_integration" / "mcp_clients").glob("*.json"):
        server = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["corpus"]
        assert Path(server["command"]).name == "corpus-mcp"
        assert "--allow-dir" in server["args"]


def test_readme_links_work_outside_github():
    import re

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", readme)
    assert targets
    assert all(target.startswith(("https://", "http://", "#", "mailto:")) for target in targets)
