# Release runbook

Current version: `0.1.0` (stable, unreleased). The package name and ownership are provisional.
This is the release runbook for a later authorized publication.

## Version source

Edit only `src/xrf_fgk/_version.py`; Hatch reads it for distribution metadata.
The 0.1.0 stable version is set in that file (classifier: 4 - Beta). Git tag convention:
`v0.1.0`. Pre-1.0 APIs may change; document changes. Do not overwrite an index version.
TestPyPI and PyPI have separate version histories: the same version can be published to both.

## Before any upload

- Confirm the final normalized distribution name on both PyPI and TestPyPI and identify
  its owner. A search result or failed page request is not a reservation.
- Confirm copyright/redistribution rights and coauthor/reused-code attribution (see to_do.md); chosen license is MIT
  with the approved LICENSE and accurate metadata. Add confirmed author and public URLs.
- Complete numerical and declared backend gates. If GPU remains untested, the release
  must not advertise validated GPU performance. Record supported OS/Python/backend matrix.
- Run a clean notebook, read README, verify schema and examples, and inspect warnings.
- Keep private reference ZIPs, manuscript, notebook outputs, datasets and credentials
  out of both source distribution and wheel. Use the existing explicit inclusion lists;
  update them to include the confirmed LICENSE.

## Build and inspect (local work authorized by the kickstart)

In an isolated environment, with the selected interpreter:

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m build
python -m twine check dist/*
python -m zipfile -l dist/xrf_fgk-0.1.0-py3-none-any.whl
python -m tarfile -l dist/xrf_fgk-0.1.0.tar.gz
```

These are build names from an example; replace them with the exact current version. Start with a clean `dist` containing only the artifacts intended for this release; archive old artifacts elsewhere rather than using a wildcard that could upload them accidentally. Build a wheel from the sdist
in a fresh directory too. Check module lists, metadata, license and version.

Create a separate environment outside the checkout, install the built wheel and its
normal dependencies, unset PYTHONPATH, copy tests to a temporary directory, and run them
there. This ensures source-tree imports cannot hide missing packaged files. Repeat with
JAX/HDF5 extras and x64 enabled. Preserve commands and actual results in validation.

## TestPyPI collaudo — explicit external authorization required

The release is driven by two GitHub Actions workflows (manual `workflow_dispatch` only):

- `.github/workflows/publish-testpypi.yml` (environment `testpypi`) — first pass.
- `.github/workflows/publish-pypi.yml` (environment `pypi`) — second pass, same version.

Both read the version from `src/xrf_fgk/_version.py` (currently `0.1.0`): they do NOT
come from the tag. To change the release version, edit that file only (and rebuild).

Flow:

1. Authorized: dispatch the TestPyPI workflow, which builds and uploads `0.1.0`.
2. Authorized: from a clean environment outside the checkout, install the exact version
   from TestPyPI (normal dependencies from PyPI, package only from TestPyPI), run the
   copied tests, verify README rendering and the installed version.
3. Only when the checks pass: dispatch the PyPI workflow with the same version.
4. After the stable upload, create/push the `v0.1.0` release on GitHub (separate
   external action, also explicit authorization).

Do not publish to PyPI with a different version than the one tested on TestPyPI.
Do not put credentials in the repository or chat.

## PyPI stable upload — separate concrete authorization

Same version (`0.1.0`), separate index. Verify artifact hashes and the clean install
against the exact committed source, record SHA256 checksums, and request approval for
those exact artifacts. Authorized uploads happen through the `publish-pypi.yml` workflow
(trusted publishing, environment `pypi`) — or, if preferred, a local `python -m twine
upload` with an owner-provided credential (never in the repository or chat). Verify
installation in another clean environment. Only then create/push the `v0.1.0` release.

The included CI workflow tests/builds only; it contains no upload or secret configuration.
