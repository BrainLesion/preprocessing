# BrainLes preprocessing

Python package `brainles_preprocessing` (Poetry): a modular toolkit for preprocessing multi-modal brain MRI (normalization, co-registration, atlas registration, brain extraction, N4 bias correction, defacing). Pipelines are configured with a preprocessor (`Preprocessor` for the atlas-centric pipeline, `NativeSpacePreprocessor` for the native space) and `Modality` objects (`brainles_preprocessing/modality.py`).

## Layout
- `brainles_preprocessing/`: package with the subpackages `brain_extraction` (HD-BET and SynthStrip), `brats`, `defacing`, `n4_bias_correction`, `normalization`, `preprocessor`, `registration` (ANTs, elastix, greedy, NiftyReg), `utils`, and the modules `modality.py`, `transform.py`, `cli.py`.
- `tests/`: pytest suite, test images in `tests/test_data/`. `example/`: example scripts and data. `docs/source/`: Sphinx documentation.

## Commands
```bash
pip install -e .[all] pytest flake8 black   # as in CI, plus black (or: poetry install --with dev)
pytest
black --check .
```
Python ^3.10. CI also runs a flake8 check for syntax errors (`--select=E9,F63,F7,F82`). Versions come from git tags (poetry-dynamic-versioning), never edit a version number.

## Project-specific review points
- The registration and brain extraction wrappers call external tools (ANTs, elastix, greedy, NiftyReg, HD-BET, SynthStrip). Check that the order of transforms, the interpolation (nearest neighbor for label maps) and the returned file paths stay correct.
- A change to a default of the preprocessing pipeline changes results of every user, it needs a note in the documentation.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude pushes only when a user with write access asks for it with `@claude`. It never pushes to the default branch and never force-pushes. It works on the branch of the pull request, or on a new branch. For a pull request from a fork it pushes to a branch `pr-N` of this repository, not to the fork. A review that nobody asked to fix does not push.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: the lint workflow checks it with black, and a separate autoformat workflow fixes it. Never write a slash command (a word that starts with `/`) in a comment, because comments can trigger that workflow.
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README and the Sphinx documentation in `docs/source`, where the repository has one) consistent, and that new behavior has a test.
