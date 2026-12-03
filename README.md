# PathoAI

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python >=3.10](https://img.shields.io/badge/Python-%3E%3D3.10-blue.svg)](pyproject.toml)
[![TensorFlow 2.20.0](https://img.shields.io/badge/TensorFlow-2.20.0-orange.svg)](requirements/base.in)
[![Streamlit 1.54.0](https://img.shields.io/badge/Streamlit-1.54.0-red.svg)](requirements/base.in)

PathoAI is a Streamlit application for lung histopathology image analysis. When a user uploads an H&E tissue image (PNG, JPEG, or TIFF), the application runs tissue classification (Benign, Adenocarcinoma, or Squamous Cell Carcinoma), cell nucleus segmentation, per-cell morphometric calculations, and PDF report generation.

PathoAI is provided for research and educational use only and is not intended for clinical diagnosis or treatment decisions. The Streamlit interface and generated PDF reports display labels in Turkish.

## Analysis pipeline and architecture

Clicking the analysis button in `app.py` runs both classification and segmentation together via `run_parallel_analysis()` (`ThreadPoolExecutor` with a 30-second timeout per task), falling back to `run_sequential_analysis()` if parallel execution fails. Sidebar controls configure microns-per-pixel calibration (`0.25` by default), Macenko stain normalization, and optional Grad-CAM heatmap generation.

```mermaid
flowchart TD
    U["Uploaded Image (PNG, JPEG, TIFF)"] --> V["ImageValidator.validate_image"]
    V --> P["preprocess_image (smart_resize, optional macenko_normalize)"]
    P --> E["run_parallel_analysis (fallback: run_sequential_analysis)"]
    E --> C["run_classification -> predict_classification"]
    E --> S["run_segmentation -> predict_segmentation"]
    C --> G["generate_gradcam (optional)"]
    S --> W["ImageProcessor.adaptive_watershed"]
    S --> H["ImageProcessor.calculate_entropy"]
    W --> M["ImageProcessor.calculate_morphometrics"]
    C --> UI1["ui/dashboard.py (render_classification_panel)"]
    G --> UI1
    W --> UI2["ui/dashboard.py (render_segmentation_panel)"]
    H --> UI2
    M --> UI2
    UI1 --> R["ReportGenerator.create_report (PDF)"]
    UI2 --> R
```

### Repository layout

| Path | Role |
|---|---|
| [`app.py`](app.py) | Streamlit entrypoint, session lifecycle, parallel/sequential inference orchestration |
| [`core/`](core) | Inference engine (`InferenceEngine`), image validation, preprocessing, watershed/morphometrics, `ModelManager`, `MemoryMonitor`, `SessionManager` |
| [`ui/dashboard.py`](ui/dashboard.py) | Streamlit styling, header, classification and segmentation panels, heatmap overlays |
| [`outputs/report_generator.py`](outputs/report_generator.py) | PDF report generation with `fpdf2` |
| [`config/settings.py`](config/settings.py) | `Config` constants, logging setup, Sentry PII scrubbing, SHA-256 model checksums |
| [`utils/`](utils) | Prometheus metrics server (`utils/metrics.py`) and audit logging (`utils/audit_logger.py`) |
| [`notebook/`](notebook) | Training notebooks for [EfficientNetV2-S (LC25000)](notebook/LC25000_EfficientNetV2_S_3_class.ipynb) and [CIA-Net (MoNuSeg)](notebook/MoNuSeg_CIA_NET.ipynb) |
| [`docs/`](docs/index.md) | Project documentation and API reference |

## Installation and running

PathoAI requires Python 3.10 or higher (`pyproject.toml`).

### Local setup

```bash
git clone https://github.com/Woffluon/PathoAI.git
cd PathoAI

python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

By default, [`.streamlit/config.toml`](.streamlit/config.toml) configures Streamlit on port `8501` with a `50` MB upload limit.

### Model files

Pre-trained Keras weights (`*.keras`) are tracked with Git LFS in [`.gitattributes`](.gitattributes) and are not stored directly in a plain checkout. [`Config`](config/settings.py) expects two files inside `models/`:

- `models/efficientnetv2s_classification.keras`
- `models/cianet_segmentation.keras`

At startup, `check_and_download_models()` in [`app.py`](app.py) checks whether both files exist on disk and stops the application with an error if either is missing; it does not download model weights automatically. Note that [`.env.example`](.env.example) and [`Dockerfile`](Dockerfile) reference `effnetv2s_best.keras` and `cia_net_final_sota.keras`, which do not match the default paths in [`config/settings.py`](config/settings.py).

### Docker and monitoring

To build and run the application container on port `7860`:

```bash
docker build -t pathoai:latest .
docker run -p 7860:7860 pathoai:latest
```

The repository also includes [`docker-compose.monitoring.yml`](docker-compose.monitoring.yml), which starts Prometheus (host port `9091`) and Grafana (host port `3000`). Inside [`app.py`](app.py), `start_metrics_server(port=9090)` exposes a `/metrics` endpoint via Flask (`utils/metrics.py`). See the [Quickstart Guide](docs/quickstart.md) for deployment details.

## Configuration

Runtime configuration is split across two modules:

- [`Config`](config/settings.py) reads `LOG_LEVEL`, `LOG_JSON_FORMAT`, `LOG_DIR`, `DEBUG`, and optional `SENTRY_DSN` / `SENTRY_ENVIRONMENT` from environment variables. Image validation limits (`50` MB max file size, `100` megapixels max, PNG/JPEG/TIFF formats), `SESSION_TIMEOUT_SECONDS` (`1800`), and model paths are class attributes in `Config`.
- [`MemoryConfig.from_env()`](core/memory/config.py) reads `MODEL_CACHE_SIZE`, `SESSION_TIMEOUT_MIN`, `MAX_SESSION_MEMORY_GB`, `MEMORY_WARNING_THRESHOLD`, `ENABLE_MEMORY_PROFILING`, `GC_AGGRESSIVENESS`, `MMAP_THRESHOLD_PIXELS`, `TILE_SIZE_HEIGHT`, `TILE_SIZE_WIDTH`, `TILE_OVERLAP`, `ENABLE_COMPRESSION`, `MONITORING_INTERVAL_SEC`, `MAX_PEAK_MEMORY_GB`, and `EMERGENCY_CLEANUP_THRESHOLD_MB`.

Reference templates are available in [`.env.example`](.env.example) and [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example).

## Testing and code quality

This repository does not currently contain a `tests/` directory or an automated test suite (`pytest` is not listed in [`requirements.txt`](requirements.txt) or [`requirements/development.in`](requirements/development.in)).

Development formatting and static analysis tools configured in [`pyproject.toml`](pyproject.toml) and [`requirements/development.in`](requirements/development.in) include `black` (line length 100), `isort`, `flake8`, `mypy`, and `pylint`.

## Documentation

| Document | Contents |
|---|---|
| [Documentation Index](docs/index.md) | Overview and navigation of all documentation files |
| [Quickstart Guide](docs/quickstart.md) | Local, Docker, and Hugging Face Spaces setup |
| [Architecture Overview](docs/architecture.md) | Component layers, model handling, and memory design |
| [Dependencies](docs/dependencies.md) | Package inventory and version pins |
| [API Reference](docs/api/README.md) | Public modules across `core/`, `ui/`, `utils/`, and `config/` |
| [Contributing Guidelines](docs/contributing.md) | Branching, formatting, commit conventions, and issue reporting |
| [License](docs/license.md) | License summary, citation, and medical disclaimer |

## Contributing and license

See [Contributing Guidelines](docs/contributing.md) before opening a pull request or issue.

PathoAI is licensed under the GNU Affero General Public License v3.0. See [`LICENSE`](LICENSE) for the full terms.
