# BrainLes preprocessing

Python package `brainles_preprocessing` (Poetry): a modular toolkit for preprocessing multi-modal brain MRI (normalization, co-registration, atlas registration, brain extraction, N4 bias correction, defacing). Pipelines are configured through the `Preprocessor` and modality objects.

## Layout
- `brainles_preprocessing/`: package with the subpackages `brain_extraction`, `brats`, `defacing`, `n4_bias_correction`, `normalization`, `preprocessor`, `registration`, `utils`.
- `tests/`: pytest suite, test images in `tests/test_data/`. `example/`: example scripts and data. `docs/source/`: Sphinx documentation.

## Commands
```bash
poetry install --with dev            # or: uv pip install -e .
poetry run pytest
poetry run black --check .
```
Python ^3.10. CI also runs a flake8 check for syntax errors (`--select=E9,F63,F7,F82`). Versions come from git tags (poetry-dynamic-versioning), never edit a version number.

## Project-specific review points
- The registration and brain extraction wrappers call external tools (ANTs, HD-BET, ...). Check that the order of transforms, the interpolation (nearest neighbor for label maps) and the returned file paths stay correct.
- A change to a default of the preprocessing pipeline changes results of every user, it needs a note in the documentation.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude only reviews and answers in this repository, it does not push to branches.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: it is done automatically by black (a maintainer comments `/format` on the pull request).
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README, `docs/`) consistent, and that new behavior has a test.
