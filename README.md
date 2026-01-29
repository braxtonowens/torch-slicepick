# torch-slicepick

[![License](https://img.shields.io/pypi/l/torch-slicepick.svg?color=green)](https://github.com/braxtonowens/torch-slicepick/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-slicepick.svg?color=green)](https://pypi.org/project/torch-slicepick)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-slicepick.svg?color=green)](https://python.org)
[![CI](https://github.com/braxtonowens/torch-slicepick/actions/workflows/ci.yml/badge.svg)](https://github.com/braxtonowens/torch-slicepick/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/braxtonowens/torch-slicepick/branch/main/graph/badge.svg)](https://codecov.io/gh/braxtonowens/torch-slicepick)

A PyTorch-based tool for automatically selecting the most informative slice from a tomogram using entropy, gradient, and edge-based features.

## Install

From source (recommended for now):

```sh
git clone https://github.com/braxtonowens/torch-slicepick.git
cd torch-slicepick

# recommended: create/activate a venv first
python -m pip install -e .
```

To run tests:

```sh
python -m pip install -e ".[test]"
pytest
```

## Usage

The primary API returns the **best slice index** (z) for a `[D, H, W]` volume:

```python
import numpy as np
import torch_slicepick

vol = np.load("tomo.npy")  # shape [D, H, W]
z = torch_slicepick.pick_slice_index_from_volume(vol, device="auto")
best_slice = vol[z]
```

Convenience helpers are also available if you want the slice array directly:

```python
best_slice = torch_slicepick.extract_slice_from_volume(vol, device="auto")
```

## Development

The easiest way to get started is to use the [github cli](https://cli.github.com)
and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
gh repo fork braxtonowens/torch-slicepick --clone
# or just
# gh repo clone braxtonowens/torch-slicepick
cd torch-slicepick
uv sync
```

Run tests:

```sh
uv run pytest
```

Lint files:

```sh
uv run pre-commit run --all-files
```
