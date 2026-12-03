# Dependencies

This document lists PathoAI's Python and system dependencies, where each dependency is declared, and how it is used in the codebase.

## Dependency Files

PathoAI organizes dependencies across the following files:

- `requirements/base.in`: Direct runtime dependencies pinned with `==`.
- `requirements/base.txt`: Locked runtime dependencies compiled from `requirements/base.in` with `pip-compile`.
- `requirements/production.in`: Currently contains only `-c base.txt` (no additional packages declared).
- `requirements/production.txt`: Currently empty (`0` bytes).
- `requirements/development.in`: Development tools constrained against `base.txt` (`-c base.txt`).
- `requirements/development.txt`: Locked development tools compiled from `requirements/development.in`.
- `requirements.txt`: Top-level locked runtime dependencies. Matches `requirements/base.txt` except for `sentry-sdk==2.19.2`, which appears in `requirements.txt` (`# via -r base.in`) but is absent from `requirements/base.in` and `requirements/base.txt`.
- `packages.txt`: Debian/Ubuntu system packages for OpenCV and Streamlit Cloud / Hugging Face Spaces deployments.

## Runtime Dependencies

### Deep Learning

| Package | Version | Source | Role in Codebase |
|---------|---------|--------|------------------|
| `tensorflow` | `2.20.0` | `base.in`, `base.txt`, `requirements.txt` | Lazily imported in `core/models/manager.py`, `core/inference/engine.py`, `core/inference/classifier.py`, and `core/memory/monitor.py` for EfficientNetV2-S and CIA-Net inference |
| `keras` | `3.13.2` | Transitive (`tensorflow`) | Accessed via `tf.keras` for loading `.keras` models and mixed-precision policy setup |
| `tensorboard` | `2.20.0` | Transitive (`tensorflow`) | Installed alongside TensorFlow |

### Numerical Computing

| Package | Version | Source | Role in Codebase |
|---------|---------|--------|------------------|
| `numpy` | `2.4.2` | `base.in`, `base.txt`, `requirements.txt` | Array processing across preprocessing, inference, postprocessing, reporting, and UI modules |
| `scipy` | `1.17.0` | `base.in`, `base.txt`, `requirements.txt` | Imported as `scipy.ndimage` in `core/analysis/postprocessing.py` for distance transforms and morphological postprocessing |
| `pandas` | `2.3.3` | `base.in`, `base.txt`, `requirements.txt` | Morphometric feature DataFrames and timestamps in `core/analysis/postprocessing.py`, `outputs/report_generator.py`, and `ui/dashboard.py` |

### Image Processing

| Package | Version | Source | Role in Codebase |
|---------|---------|--------|------------------|
| `opencv-python-headless` | `4.13.0.92` | `base.in`, `base.txt`, `requirements.txt` | Imported as `cv2` for image decoding, resizing, color conversion, Macenko normalization, and heatmap overlays (headless variant avoids GUI X11 requirements) |
| `scikit-image` | `0.26.0` | `base.in`, `base.txt`, `requirements.txt` | Imported from `skimage` (`peak_local_max`, `regionprops`, `watershed`) in `core/analysis/postprocessing.py` |
| `pillow` | `12.1.1` | Transitive (`fpdf2`, `imageio`, `matplotlib`, `scikit-image`, `streamlit`, `tensorboard`) | Imported directly as `PIL.Image` in `core/analysis/preprocessing.py` and `core/memory/session_manager.py` for image validation and compression |
| `albumentations` | `2.0.8` | `base.in`, `base.txt`, `requirements.txt` | Pinned in requirements, but not currently imported by any `.py` module (Macenko stain normalization in `core/analysis/preprocessing.py` uses `numpy` and `cv2`) |

### Visualization

| Package | Version | Source | Role in Codebase |
|---------|---------|--------|------------------|
| `matplotlib` | `3.10.8` | `base.in`, `base.txt`, `requirements.txt` | Imported as `matplotlib.pyplot` in `ui/dashboard.py` for probability and morphometric distribution plots |
| `seaborn` | `0.13.2` | `base.in`, `base.txt`, `requirements.txt` | Imported in `ui/dashboard.py` for statistical chart styling |

### Web Framework

| Package | Version | Source | Role in Codebase |
|---------|---------|--------|------------------|
| `streamlit` | `1.54.0` | `base.in`, `base.txt`, `requirements.txt` | Web dashboard entrypoint in `app.py` and UI components in `ui/dashboard.py` |
| `flask` | `3.1.0` | `base.in`, `base.txt`, `requirements.txt` | Serves the `/metrics` HTTP endpoint in a background daemon thread in `utils/metrics.py` |

### Monitoring and System Utilities

| Package | Version | Source | Role in Codebase |
|---------|---------|--------|------------------|
| `prometheus-client` | `0.21.1` | `base.in`, `base.txt`, `requirements.txt` | Defines `Counter`, `Gauge`, and `Histogram` metrics and exposes `generate_latest()` in `utils/metrics.py` |
| `psutil` | `6.1.1` | `base.in`, `base.txt`, `requirements.txt` | Process RSS and system memory monitoring in `app.py`, `core/memory/monitor.py`, and `utils/metrics.py` |
| `sentry-sdk` | `2.19.2` | `requirements.txt` only (absent from `base.in` and `base.txt`) | Lazily imported in `config/settings.py` (`Config.setup_sentry()`); skipped with a warning if not installed |

### Report Generation and Networking

| Package | Version | Source | Role in Codebase |
|---------|---------|--------|------------------|
| `fpdf2` | `2.7.6` | `base.in`, `base.txt`, `requirements.txt` | Imported as `from fpdf import FPDF` in `outputs/report_generator.py` to generate downloadable PDF reports |
| `requests` | `2.32.5` | `base.in`, `base.txt`, `requirements.txt` | Pinned in requirements, but not currently imported by any `.py` module (`Dockerfile` health check uses Python's standard library `urllib.request`) |

## Transitive Runtime Dependencies

Locked in both `requirements/base.txt` and `requirements.txt`:

- TensorFlow stack: `absl-py==2.4.0`, `astunparse==1.6.3`, `flatbuffers==25.12.19`, `gast==0.7.0`, `google-pasta==0.2.0`, `grpcio==1.78.0`, `h5py==3.15.1`, `libclang==18.1.1`, `ml-dtypes==0.5.4`, `opt-einsum==3.4.0`, `protobuf==6.33.5`, `tensorboard-data-server==0.7.2`, `termcolor==3.3.0`, `wrapt==2.1.1`
- Streamlit stack: `altair==6.0.0`, `blinker==1.9.0`, `cachetools==6.2.6`, `gitpython==3.1.46`, `pyarrow==23.0.0`, `pydeck==0.9.1`, `tenacity==9.1.4`, `toml==0.10.2`, `tornado==6.5.4`, `watchdog==6.0.0`
- Image and schema stack: `albucore==0.0.24`, `annotated-types==0.7.0`, `imageio==2.37.2`, `jsonschema-specifications==2025.9.1`, `networkx==3.6.1`, `pydantic==2.12.5`, `pydantic-core==2.41.5`, `pyyaml==6.0.3`, `tifffile==2026.1.28`
- Plotting stack: `contourpy==1.3.3`, `cycler==0.12.1`, `fonttools==4.61.1`, `kiwisolver==1.4.9`, `pyparsing==3.3.2`
- Shared utilities: `attrs==25.4.0`, `certifi==2026.1.4`, `charset-normalizer==3.4.4`, `click==8.3.1`, `colorama==0.4.6`, `defusedxml==0.7.1`, `gitdb==4.0.12`, `idna==3.11`, `itsdangerous==2.2.0`, `jinja2==3.1.6`, `jsonschema==4.26.0`, `lazy-loader==0.4`, `markdown==3.10.2`, `markdown-it-py==4.0.0`, `markupsafe==3.0.3`, `mdurl==0.1.2`, `namex==0.1.0`, `narwhals==2.16.0`, `optree==0.18.0`, `packaging==26.0`, `pygments==2.19.2`, `python-dateutil==2.9.0.post0`, `pytz==2025.2`, `referencing==0.37.0`, `rich==14.3.2`, `rpds-py==0.30.0`, `simsimd==6.5.12`, `six==1.17.0`, `smmap==5.0.2`, `stringzilla==4.6.0`, `typing-extensions==4.15.0`, `typing-inspection==0.4.2`, `tzdata==2025.3`, `urllib3==2.6.3`, `werkzeug==3.1.5`, `wheel==0.46.3`

## Development Dependencies

Declared in `requirements/development.in` and locked in `requirements/development.txt` (with `-c base.txt` constraints):

| Package | Spec in `development.in` | Locked in `development.txt` | Purpose |
|---------|--------------------------|-----------------------------|---------|
| `pip-tools` | `==7.4.1` | `7.4.1` | Compiles `.in` files into locked `.txt` files via `pip-compile` |
| `pip-audit` | `==2.7.3` | `2.7.3` | Audits dependencies for known vulnerabilities |
| `black` | `==24.10.0` | `24.10.0` | Code formatter (`line-length = 100` in `pyproject.toml`) |
| `isort` | `==5.13.2` | `5.13.2` | Import sorter (`profile = "black"`, `line_length = 100` in `pyproject.toml`) |
| `flake8` | `==7.1.1` | `7.1.1` | Style and lint checks |
| `mypy` | `==1.14.1` | `1.14.1` | Static type checker (`[tool.mypy]` in `pyproject.toml`) |
| `pylint` | unpinned | `4.0.4` | Static code analyzer |
| `pre-commit` | unpinned | `4.5.1` | Git hook runner (no `.pre-commit-config.yaml` is currently in the repository) |
| `sphinx` | `>=7.0.0` | `9.0.4` | Documentation generator (no Sphinx `conf.py` is currently in the repository) |
| `sphinx-rtd-theme` | `>=2.0.0` | `3.1.0` | Sphinx theme |

Note that `requirements/development.txt` only constrains against `base.txt` (`-c base.txt`) and does not include runtime dependencies (`-r base.txt`). Install both `requirements.txt` (or `requirements/base.txt`) and `requirements/development.txt` for a full development environment. `pytest` is not listed in `requirements/development.in` or `requirements/development.txt`.

## System Dependencies

Declared in [packages.txt](../packages.txt) and installed in the `Dockerfile` runtime stage (`python:3.10-slim`):

- `ffmpeg`
- `libsm6`
- `libxext6`
- `libglib2.0-0`
- `libgl1`

`Dockerfile` additionally installs `ca-certificates` in the runtime stage, and `build-essential`, `git`, `libsm6`, `libxext6`, and `libglib2.0-0` in the `builder` stage.

## Python Version Requirement

- `pyproject.toml` sets `requires-python = ">=3.10"` and the `Programming Language :: Python :: 3.10` classifier.
- `Dockerfile` uses `FROM python:3.10-slim`.
- `[tool.mypy]` in `pyproject.toml` targets `python_version = "3.10"`.

## Installation and Compilation

### Runtime Installation

```bash
# Standard local installation (includes sentry-sdk)
pip install -r requirements.txt

# Or base locked dependencies only (used by Dockerfile)
pip install -r requirements/base.txt
```

### Development Installation

```bash
pip install -r requirements.txt
pip install -r requirements/development.txt
```

### Recompiling Requirement Locks

With `pip-tools` installed:

```bash
pip-compile requirements/base.in --output-file requirements/base.txt
pip-compile requirements/development.in --output-file requirements/development.txt
```

### Vulnerability Scanning

```bash
pip-audit -r requirements.txt
```

## Licensing Note

PathoAI is licensed under AGPL-3.0 (`LICENSE`; see [License](license.md)). When adding or upgrading third-party packages, verify license compatibility of new dependencies before locking them.

## Common Installation Issues

### TensorFlow Installation Fails

Check that Python is `3.10` or newer and upgrade `pip`:

```bash
python --version
pip install --upgrade pip
```

### Missing `libGL.so.1` on Linux

Install the OpenCV runtime libraries from `packages.txt`:

```bash
# Ubuntu/Debian
sudo apt-get install libgl1 libglib2.0-0 libsm6 libxext6 ffmpeg
```

### `cv2` Import Conflicts

If both `opencv-python` and `opencv-python-headless` are present in the same environment, remove both and reinstall the pinned headless package:

```bash
pip uninstall opencv-python opencv-python-headless
pip install opencv-python-headless==4.13.0.92
```

For setup and runtime instructions, see the [Quickstart Guide](quickstart.md).
