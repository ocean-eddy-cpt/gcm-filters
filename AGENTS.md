# AGENTS.md

## Repository Layout

- **`gcm_filters/`** — Core package:
  - [`__init__.py`](gcm_filters/__init__.py): Exports `Filter`, `FilterShape`, `GridType`, `required_grid_vars`, and `__version__`.
  - [`filter.py`](gcm_filters/filter.py): `Filter` dataclass, `FilterShape` (`GAUSSIAN`, `TAPER`), Chebyshev polynomial approximation (`_compute_filter_spec`), and `xarray.apply_ufunc` execution wrappers (`apply` for scalar `DataArray`/`Dataset`, `apply_to_vector` for vector components).
  - [`kernels.py`](gcm_filters/kernels.py): `GridType` enum, `ALL_KERNELS` registry, `required_grid_vars()`, base classes (`BaseScalarLaplacian`, `BaseVectorLaplacian`, `AreaWeightedMixin`), and 11 concrete 2D Laplacian implementations.
  - [`gpu_compat.py`](gcm_filters/gpu_compat.py): CuPy/NumPy dispatch helper (`get_array_module`, `ArrayType`).
- **`tests/`** — Pytest suite:
  - [`conftest.py`](tests/conftest.py): Session-scoped synthetic grid fixtures (`scalar_grids`, `irregular_grids`, `tripolar_grids`, `vector_grids`) as both NumPy arrays and `xarray.DataArray`s.
  - [`test_filter.py`](tests/test_filter.py), [`test_filter_validation.py`](tests/test_filter_validation.py): Filter spec, conservation, dataset handling, and regression tests against [`test_data_filter/`](tests/test_data_filter).
  - [`test_kernels.py`](tests/test_kernels.py), [`test_kernels_validation.py`](tests/test_kernels_validation.py): Kernel conservation, flux symmetry, tripolar seam exchanges, solid-body rotation invariance, and regression tests against [`test_data_kernels/`](tests/test_data_kernels).
- **`ci/`** — Conda environment specs ([`environment.yml`](ci/environment.yml), [`environment_docs.yml`](ci/environment_docs.yml)).
- **Configuration** — [`pyproject.toml`](pyproject.toml) (build system, `pytest`, `isort`), [`setup.cfg`](setup.cfg) (metadata, dependencies, `flake8`, `check-manifest`), [`coverage.toml`](coverage.toml).

---

## Running Tests (Conda Environment)

1. **Create/activate the Conda environment** (defined in [`ci/environment.yml`](ci/environment.yml), `conda-forge` channel, Python >= 3.9, `numpy`, `scipy`, `xarray`, `matplotlib`, `zarr`, `pytest`, `pytest-lazy-fixtures`, `coverage`):
   ```bash
   conda activate gcm-filters-env
   python -m pip install -e .
   ```
2. **Run the test suite** ([`pyproject.toml`](pyproject.toml) sets `minversion = "6.0"`, `addopts = "-v"`, `testpaths = ["tests"]`):
   ```bash
   pytest
   ```
3. **Run a specific test file or test**:
   ```bash
   pytest tests/test_kernels.py -k test_conservation
   ```
4. **Run with coverage** (matching [`.github/workflows/tests.yaml`](.github/workflows/tests.yaml)):
   ```bash
   coverage run --rcfile=coverage.toml -m pytest --verbose tests/*
   coverage report -m
   ```

---

## Key Code Conventions

- **Laplacian Kernel Design (`gcm_filters/kernels.py`)**:
  - Subclass `BaseScalarLaplacian` or `BaseVectorLaplacian` (and `AreaWeightedMixin` for fixed-factor area-weighted regular grids where `dx_min` must be `1`).
  - Decorate with `@dataclass`, set `is_dimensional: bool` on the class, and declare required grid metrics/masks as dataclass fields annotated with `ArrayType`. `required_grid_args()` inspects `__annotations__` to determine expected `grid_vars` keys.
  - Register new kernels in `GridType` and `ALL_KERNELS[GridType.<NAME>]`.
- **Dimension Ordering & Indexing**:
  - *Note: The rules below apply to the existing 2D filters and may expand when support for 1D and higher-dimensional (ND, e.g., 3D) filters is designed.*
  - `Filter.apply(ds, dims)` and `Filter.apply_to_vector(ufield, vfield, dims)` currently require `len(dims) == 2` ordered as `(y_dim, x_dim)` / `(lat_dim, lon_dim)`. All `grid_vars` `DataArray`s must share those same core `dims`.
  - `xr.apply_ufunc(..., dask="parallelized")` moves `dims` to the last two axes of raw arrays. Inside 2D kernels, index spatial axes using negative indices (`axis=-2` for meridional/`y`, `axis=-1` for zonal/`x`, and ellipsis `...` for leading dimensions).
- **GPU / CuPy Compatibility**:
  - Obtain the array module dynamically via `np = get_array_module(field)` from `gcm_filters.gpu_compat` instead of calling top-level `numpy` functions directly in kernels.
  - Replace NaNs at the start of kernel evaluation with `np.nan_to_num(field)`.
- **Style & Linting**:
  - `flake8` ([`setup.cfg`](setup.cfg)): `max-line-length = 105`, `select = C,E,F,W,B,B950`, `ignore = E203, E501, W503`.
  - `isort` ([`pyproject.toml`](pyproject.toml)): `known_third_party = ["numpy", "pytest", "pytest_lazy_fixtures", "scipy", "setuptools", "xarray", "zarr"]`.
