# Releasing a version

Notes for the maintainer. Nothing here runs by itself except the workflow started by the tag.

1. Update the version in `corpus/__init__.py`, `package.json`, `package-lock.json`, `CITATION.cff`,
   `.zenodo.json` and the citation in `README.md`. `tests/test_packaging.py` checks that they agree.
2. Replace *Unreleased* with the date in `CHANGELOG.md`.
3. Run the checks of [CONTRIBUTING.md](../CONTRIBUTING.md) and build the packages:

   ```bash
   python -m pip install build twine
   python -m build && twine check --strict dist/corpus_tem-*
   ```

4. Merge into `main` and push the tag `v<version>`. The *Release* workflow builds the installers,
   tests them and publishes the GitHub release.

## Pending: PyPI

The name `corpus-tem` has not been registered. Before the first upload, check that it is free,
create the project with [trusted publishing](https://docs.pypi.org/trusted-publishers/) and try the
packages on TestPyPI. Afterwards, change the installation commands in the README, `llms.txt`,
`AGENTS.md` and `docs/` to `pip install "corpus-tem[mcp]"`.

## Pending: MCP registry

The [official registry](https://github.com/modelcontextprotocol/registry) lists servers that are
already published as packages, so PyPI comes first. It needs a `server.json` file and proof that the
package belongs to the same author. Follow its current instructions when the time comes, because the
format may change.
