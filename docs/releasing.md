# Release runbook

No publication was performed. These are instructions for a later authorized release.
The current name and ownership are provisional. First stable target: 0.1.0.

## Version source

Edit only `src/xrf_fgk/_version.py`; Hatch reads it for distribution metadata.
Suggested progression: `0.1.0.dev0`, `0.1.0.dev1`, `0.1.0rc1`, then `0.1.0`.
Git tag convention after review: `v0.1.0`. Pre-0.1 APIs may change; document changes.
Do not overwrite an index version. Release-candidate and stable archives are distinct
versions and must each be built and checked after their version change.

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
python -m zipfile -l dist/xrf_fgk-0.1.0.dev0-py3-none-any.whl
python -m tarfile -l dist/xrf_fgk-0.1.0.dev0.tar.gz
```

Replace filenames with the exact current version. Start with a clean `dist` containing
only the artifacts intended for this release; archive old artifacts elsewhere rather
than using a wildcard that could upload them accidentally. Build a wheel from the sdist
in a fresh directory too. Check module lists, metadata, license and version.

Create a separate environment outside the checkout, install the built wheel and its
normal dependencies, unset PYTHONPATH, copy tests to a temporary directory, and run them
there. This ensures source-tree imports cannot hide missing packaged files. Repeat with
JAX/HDF5 extras and x64 enabled. Preserve commands and actual results in validation.

## TestPyPI upload — explicit external authorization required

Prepare exact artifact names, version and evidence first, then ask for authorization.
Use trusted publishing or an owner-provided token through the normal secure mechanism;
do not put credentials in the repository or chat. Once authorized:

```bash
python -m twine upload --repository testpypi dist/EXACT_REVIEWED_WHEEL dist/EXACT_REVIEWED_SDIST
```

`EXACT_REVIEWED_*` are placeholders, not actual filenames. Do not copy them literally.
For a clean TestPyPI smoke test, install the declared dependencies from the normal PyPI
index first, then install only the package from TestPyPI:

```bash
python -m pip install numpy
python -m pip install --no-deps --index-url https://test.pypi.org/simple/ xrf-fgk==0.1.0rc1
python -c "import xrf_fgk; print(xrf_fgk.__version__)"
```

Run copied numerical tests and an example outside the source checkout. Do not mix indexes
using an extra index for arbitrary dependency resolution. Confirm README rendering and
that the retrieved version matches the reviewed release candidate.

## PyPI stable upload — separate concrete authorization

After release-candidate checks, change to 0.1.0, update changelog/status and rebuild.
Repeat artifact and clean-install checks, record SHA256 hashes, and request approval
for those exact stable artifacts. Authorized upload uses `python -m twine upload` with
explicit reviewed paths. Verify installation in another clean environment.
Only then create/push a release tag if that external action has also been authorized.
The included CI workflow tests/builds only; it contains no upload or secret configuration.
