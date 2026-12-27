# Release checklist

## Once, before the first release

- [ ] Decide on the names: `streamlens-ml` on PyPI and the `@streamlens` scope on npm. Both were
      unclaimed when checked in December 2026; check again.
- [ ] PyPI: add a [pending trusted publisher](https://docs.pypi.org/trusted-publishers/) for
      `vrajpatell/streamlens`, workflow `release.yml`, environment `pypi`.
- [ ] npm: create the scope, and configure trusted publishing for `release.yml`, environment `npm`.
      A new package may need one manual publish first.
- [ ] GitHub: create the environments `pypi` and `npm` with a required reviewer; enable private
      vulnerability reporting, branch protection for `main`, and Pages for the documentation.

## Every release

- [ ] CI is green on `main`, including the weekly compatibility run.
- [ ] Try real models once: `python examples/02_webcam_classification.py --model
      google/mobilenet_v2_1.0_224` and `03`, `04` as documented in the examples.
- [ ] If performance-relevant code changed, run `python benchmarks/run.py` on a quiet machine and
      update `docs/performance.md` with the raw results.
- [ ] Update the screenshots if the dashboard changed.
- [ ] Set the version in `src/streamlens/_version.py` and `packages/typescript-client/package.json`
      (`0.1.0a1` in Python is `0.1.0-alpha.1` in npm), then run `npm install`.
- [ ] Move the *Unreleased* changelog entries under the new version and date.
- [ ] Merge, then tag: `git tag -s v0.1.0a1 -m "StreamLens 0.1.0a1" && git push origin v0.1.0a1`.

The tag starts `release.yml`: it builds, tests the wheel in a clean environment, and creates a
**draft** GitHub release. Publishing to PyPI and npm waits for approval in the environments.

- [ ] Read the draft, attach nothing by hand, approve the publish jobs, publish the release.
- [ ] In a new environment: `pip install "streamlens-ml[ui]==0.1.0a1"` and `streamlens demo`.
- [ ] Update the install instructions if this is the first release.

A bad release is yanked on PyPI (`pip` then ignores it), not deleted, and followed by a fixed
version.
