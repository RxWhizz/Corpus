# Releasing a version

The desktop installers and Python distributions use the same version tag. No upload occurs
from a local build. Pushing a `v<version>` tag starts two independent workflows.

## Prepare the version

1. Update `corpus/__init__.py`, `package.json`, `package-lock.json`, `CITATION.cff`,
   `.zenodo.json` and the citation in `README.md`. The packaging tests check the versions.
2. Move the release entries from *Unreleased* into the version section of
   `CHANGELOG.md` and set its date when releasing.
3. Run the checks in [CONTRIBUTING.md](../CONTRIBUTING.md). If the interface or measurement
   modes changed, also run `npm run check:node` and `npm run qa:gui`.
4. Build and check the Python distributions locally.

   ```bash
   python -m pip install build twine
   python -m build
   python -m twine check --strict dist/corpus_tem-*
   ```

## Configure trusted publishing for the first release

The name `corpus-tem` was unregistered on both indexes when this release was prepared.
Check availability again before registering. A pending publisher does not reserve the name.

In GitHub, create environments named `testpypi` and `pypi` under
**Settings → Environments**. Configure protection rules for `pypi` as appropriate.
In the publishing settings of each index, add a pending GitHub Actions publisher with
these values.

| Field | TestPyPI | PyPI |
|---|---|---|
| Project name | `corpus-tem` | `corpus-tem` |
| Owner | `RxWhizz` | `RxWhizz` |
| Repository | `Corpus` | `Corpus` |
| Workflow filename | `pypi.yml` | `pypi.yml` |
| Environment | `testpypi` | `pypi` |

Use [TestPyPI publishing settings](https://test.pypi.org/manage/account/publishing/) and
[PyPI publishing settings](https://pypi.org/manage/account/publishing/). No API token or
password is needed in GitHub. If the project already exists and you own it, add the
publisher in the project's publishing settings instead.

## Release

1. Merge the reviewed changes into `main` and verify the version and changelog date.
2. Create and push the matching tag, for example `v1.3.0`, only when ready to release.
3. `pypi.yml` builds and checks the wheel and sdist, uploads them to TestPyPI, downloads
   and verifies the wheel, and installs its MCP extra before publishing the same
   distributions to PyPI. A failed check stops the production upload. The publishing jobs
   use GitHub OIDC with separate environments.
4. `release.yml` independently tests and builds the desktop installers and creates the
   GitHub release. A manual dry run of that workflow does not publish Python packages.
5. Confirm the PyPI page and install `corpus-tem` and `corpus-tem[mcp]` in a clean
   environment. The PyPI installation commands in the README, agent guides and docs
   apply once the package is available. The pip package contains only the Python core.
   AI is optional and its runtime and model have separate AGPL-3.0 licensing.

PyPI and TestPyPI do not allow replacing an uploaded version. If a test upload succeeded
and a later job failed, rerun the failed jobs without rebuilding or re-uploading the
same version. For changed distributions, prepare a new version and tag.

## Pending: MCP registry

The [official registry](https://github.com/modelcontextprotocol/registry) lists servers that are
already published as packages, so PyPI comes first. It needs a `server.json` file and proof that the
package belongs to the same author. Follow its current instructions when the time comes, because the
format may change.
