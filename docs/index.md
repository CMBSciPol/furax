<p align="center">
  <img src="assets/furax_logo.svg" alt="Furax logo" width="300">
</p>

# Furax Documentation

**Furax** is a Framework for Unified and Robust data Analysis with JAX, providing building
blocks for solving inverse problems in astrophysical and cosmological domains.
It focuses on Cosmic Microwave Background (CMB) analysis with two main components:

1. **Linear Operators** (`furax.core`): Composable linear algebra operators built on top of JAX
   and Lineax
2. **Stokes Parameters & Landscapes** (`furax.obs`): Data structures for CMB polarization analysis

## Key Features

🚀 **High Performance**: Built on JAX for GPU acceleration and just-in-time compilation

🔧 **Composable Operators**: Mathematical operators that compose naturally with `@` and `+`

🌌 **CMB-Ready**: Specialized data structures for polarization analysis and sky pixelization

🔬 **Scientific Computing**: Integration with HEALPix, AstroPy, and the broader scientific Python
ecosystem

📊 **Flexible Analysis**: Support for component separation, mapmaking, and likelihood analysis

## Getting Started

Install Furax with:

```bash
pip install furax
```

!!! note
    Transposing spherical harmonic transforms (`furax.math.sht`) requires an `s2fft` fix ([#380](https://github.com/astro-informatics/s2fft/pull/380)) that is not yet released.
    Until the next release, install `s2fft` from GitHub alongside Furax:

    ```bash
    uv add "s2fft @ git+https://github.com/astro-informatics/s2fft"
    pip install "s2fft @ git+https://github.com/astro-informatics/s2fft"
    ```

Optional extras are available for additional features:

```bash
# Component separation (adds PySM3)
pip install furax[comp_sep]

# Mapmaking utilities
pip install furax[mapmaking]

# Instrument interfaces (SO, TOAST, LiteBIRD)
pip install furax[interfaces]
```

For development:

```bash
git clone https://github.com/CMBSciPol/furax.git
cd furax
pip install -e .[dev]
```

## Quick Example

```python
import jax.numpy as jnp
import jax.random as jr
from furax import DiagonalOperator
from furax.obs.landscapes import HealpixLandscape

# Create a HEALPix landscape for polarization data
landscape = HealpixLandscape(nside=32, stokes='QU')

# Generate random Stokes parameters
stokes_data = landscape.normal(jr.key(42))

# Create a diagonal operator for weighting
weights = jnp.ones(landscape.size)
weight_op = DiagonalOperator(weights, in_structure=landscape.structure)

# Apply the operator
weighted_data = weight_op(stokes_data)
```

## Documentation Contents

- **User Guide**: [Getting started](user-guide/getting-started.md),
  [Data structures](user-guide/data-structures.md), [Operators](user-guide/operators.md),
  [Distributing work](user-guide/distributing-work.md), [Ensembles](user-guide/ensembles.md),
  [Mapping SO observations](user-guide/so-mapmaking.md)
- **Examples**: [Component separation](examples/component_separation.md),
  [Mapmaking](examples/mapmaking.md)
- **API Reference**: generated from the [`furax`](api/furax/index.md) source tree, one page per public module
- **Development**: [Contributing](development/contributing.md),
  [Changelog](development/changelog.md)
- **For language models**: [`llms.txt`](llms.txt) indexes a
  Markdown version of these pages, to give to a coding assistant

## Citing Furax

If you use Furax in your work, please cite the [paper](https://arxiv.org/abs/2603.19600):

> Chanial et al., *Furax: A Modular JAX Framework for Linear Operators in Astrophysical and
> Cosmological Data Analysis*, arXiv:2603.19600 (2026).
