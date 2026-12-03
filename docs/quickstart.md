# Quickstart Guide

This guide covers local installation, Docker deployment, configuration, and running PathoAI.

## Prerequisites

- Python 3.10 or higher (`requires-python = ">=3.10"` in `pyproject.toml`)
- Git and Git LFS (`.gitattributes` tracks `.keras`, `.zip`, and `.mp4` files with LFS)
- Optional: Docker and Docker Compose

## Installation Methods

### Method 1: Local Installation with pip

1. Clone the repository:

```bash
git clone https://github.com/Woffluon/PathoAI.git
cd PathoAI
```

2. Create and activate a virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

3. Install Python dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you want to omit optional Sentry error tracking (`sentry-sdk`), install `requirements/base.txt` instead of `requirements.txt`.

On Debian/Ubuntu Linux systems, OpenCV requires the system libraries listed in [packages.txt](../packages.txt):

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg libsm6 libxext6 libglib2.0-0 libgl1
```

4. Ensure model files are present in `models/`:

`config/settings.py` expects two Keras model files at runtime:

- `models/efficientnetv2s_classification.keras`
- `models/cianet_segmentation.keras`

If your Git remote stores these weights in Git LFS, pull them before starting the app:

```bash
git lfs pull
```

At startup, `check_and_download_models()` in `app.py` creates `models/` if missing and verifies that both files exist on disk. It does not download missing weights automatically.

5. Run the application:

```bash
streamlit run app.py
```

By default, `.streamlit/config.toml` binds Streamlit to `0.0.0.0:8501`, so the dashboard is available at `http://localhost:8501`. On startup, `app.py` also launches a Flask Prometheus metrics server on port `9090` (`http://localhost:9090/metrics`).

### Method 2: Docker Deployment

1. Build the Docker image:

```bash
# Using the build script (pulls Git LFS files and sets OCI metadata build args)
bash build.sh

# Or manually
docker build -t pathoai:latest .
```

Note on `Dockerfile` model filenames: `Dockerfile` checks at build time for `models/effnetv2s_best.keras` and `models/cia_net_final_sota.keras` (larger than 1024 bytes), whereas `config/settings.py` loads `models/efficientnetv2s_classification.keras` and `models/cianet_segmentation.keras` at runtime. Both sets of names are currently out of sync between `Dockerfile` and `config/settings.py`. Also note that `Dockerfile` installs `requirements/base.txt` and `requirements/production.txt`, which does not include `sentry-sdk`.

2. Run the container:

```bash
docker run -p 7860:7860 pathoai:latest
```

Access the application at `http://localhost:7860`. The container runs as non-root user `pathoai` (UID `1000`), sets `PORT=7860`, `DEBUG=false`, `LOG_LEVEL=WARNING`, and `TMPDIR=/tmp/pathoai`, and runs a health check against `http://localhost:7860/_stcore/health`. To expose the Prometheus `/metrics` endpoint from the container, also publish port `9090` (`-p 9090:9090`).

3. Optional monitoring stack:

```bash
docker compose -f docker-compose.monitoring.yml up -d
```

`docker-compose.monitoring.yml` starts Prometheus (`http://localhost:9091`, mapped to container port `9090`) and Grafana (`http://localhost:3000`, default admin password `admin`). It does not start the PathoAI app container itself.

Note the following setup details in `docker-compose.monitoring.yml` and `prometheus.yml`:

- `prometheus.yml` scrapes `pathoai:9090` on the `monitoring` Docker network, so your PathoAI container must be attached to that network with container name or alias `pathoai`.
- `docker-compose.monitoring.yml` mounts `./grafana/dashboards:/etc/grafana/provisioning/dashboards:ro`, though `./grafana/dashboards` is not currently present in the repository.
- `prometheus-alerts.yml` defines Prometheus alert rules, but it is not referenced in `prometheus.yml` or mounted in `docker-compose.monitoring.yml` by default.

### Method 3: Hugging Face Spaces

For Streamlit-based deployments such as Hugging Face Spaces:

- `packages.txt` provides the required Debian packages (`ffmpeg`, `libsm6`, `libxext6`, `libglib2.0-0`, `libgl1`).
- `.streamlit/config.toml` configures `port = 8501`, `address = "0.0.0.0"`, `headless = true`, `enableCORS = false`, `enableXsrfProtection = true`, `maxUploadSize = 50`, and `gatherUsageStats = false`.
- `.streamlit/secrets.toml.example` provides a template for secret keys, though `config/settings.py` and `core/memory/config.py` read configuration from OS environment variables (`os.getenv`) rather than `st.secrets`.

## Configuration

PathoAI does not bundle `python-dotenv` or automatically parse `.env` files. Export variables in your shell, source your `.env` file, or pass `--env-file .env` to `docker run`.

### Application and Logging Variables (`config/settings.py`)

| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | `INFO` | Console log threshold (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `LOG_JSON_FORMAT` | `false` | Set to `true` to emit single-line JSON logs via `JSONFormatter` |
| `LOG_DIR` | `/tmp/pathoai` (if `/tmp` exists) or `./logs` | Directory for `app.log`, `error.log`, and `audit.log` |
| `DEBUG` | `false` | Sets `Config.DEBUG_MODE`; shows full tracebacks in the UI on analysis errors |
| `SENTRY_DSN` | Unset | Sentry DSN; initializes Sentry when `sentry-sdk` is installed |
| `SENTRY_ENVIRONMENT` | `production` | Sentry environment tag |

### Memory Management Variables (`core/memory/config.py`)

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_CACHE_SIZE` | `2` | Maximum number of models kept in the `ModelManager` LRU cache |
| `SESSION_TIMEOUT_MIN` | `30` | Inactive session timeout in minutes for `SessionManager` |
| `MAX_SESSION_MEMORY_GB` | `10.0` | Maximum total memory across sessions in GB |
| `MEMORY_WARNING_THRESHOLD` | `90.0` | System memory usage percentage that triggers warnings (`0 < value <= 100`) |
| `ENABLE_MEMORY_PROFILING` | `false` | Enable detailed memory profiling (`true` or `false`) |
| `GC_AGGRESSIVENESS` | `moderate` | Garbage collection mode (`low`, `moderate`, or `high`) |
| `MMAP_THRESHOLD_PIXELS` | `4000000` | Pixel count threshold for memory-mapped file loading |
| `TILE_SIZE_HEIGHT` | `512` | Tile height in pixels for large-image processing |
| `TILE_SIZE_WIDTH` | `512` | Tile width in pixels for large-image processing |
| `TILE_OVERLAP` | `64` | Overlap between tiles in pixels |
| `ENABLE_COMPRESSION` | `false` | Compress image data stored in `SessionManager` (`true` or `false`) |
| `MONITORING_INTERVAL_SEC` | `1.0` | Background memory sampling interval in seconds |
| `MAX_PEAK_MEMORY_GB` | `1.5` | Target maximum peak memory per operation in GB |
| `EMERGENCY_CLEANUP_THRESHOLD_MB` | `500.0` | Available memory threshold in MB that triggers emergency cleanup |

### Notes on `.env.example`

`.env.example` includes several keys that are currently hardcoded or ignored in Python code:

- `MODEL_DIR`, `CLS_MODEL_PATH`, and `SEG_MODEL_PATH`: `config/settings.py` hardcodes `MODEL_DIR = <repo>/models`, `efficientnetv2s_classification.keras`, and `cianet_segmentation.keras` without calling `os.getenv`, while `.env.example` lists `effnetv2s_best.keras` and `cia_net_final_sota.keras`.
- `SESSION_TIMEOUT_SECONDS` and `SESSION_TIMEOUT_MINUTES`: `Config.SESSION_TIMEOUT_SECONDS` is hardcoded to `1800`, and `MemoryConfig.from_env()` reads `SESSION_TIMEOUT_MIN` (not `SESSION_TIMEOUT_MINUTES`).
- `MAX_MEMORY_PERCENT`, `AGGRESSIVE_GC`, `MAX_FILE_SIZE`, `MAX_PIXELS`, `ALLOWED_ORIGINS`, `METRICS_PORT`, and `ENABLE_METRICS`: not read via `os.getenv` in Python (`app.py` always calls `start_metrics_server(port=9090)`).
- `PORT`: set in `Dockerfile` ENV, while the Docker `CMD` passes `--server.port=7860` explicitly.

## Usage

The Streamlit UI labels are in Turkish:

1. Upload a histopathology image under `Dijital Lam Görüntüsü Yükle` (`png`, `jpg`, `jpeg`, or `tif`).
2. Adjust sidebar settings if needed:
   - `Mikron/Piksel Oranı` (`0.01` to `2.00`, default `0.25` µm/px)
   - `Boya Normalizasyonu (Macenko)` (default enabled)
   - `Grad-CAM Isı Haritası` (default enabled)
3. Click `Klinik Analizi Başlat`. Both tissue classification and nucleus segmentation run together in parallel (falling back to sequential execution if parallel inference fails).
4. Review the predicted tissue class (`Benign (Normal Doku)`, `Adenocarcinoma (Akciğer Kanseri Tip 1)`, or `Squamous Cell Carcinoma (Akciğer Kanseri Tip 2)`), Grad-CAM overlay, segmentation masks, and morphometric statistics.
5. Click `PDF Rapor Oluştur`, then `Raporu İndir` to save the PDF report.

### Image Validation Limits

Enforced by `Config` and `ImageValidator.validate_image`:

- Maximum file size: 50 MB (`Config.MAX_FILE_SIZE = 52428800`, matching `.streamlit/config.toml` `maxUploadSize = 50`)
- Maximum pixel count: 100,000,000 pixels (`Config.MAX_PIXELS`)
- Accepted formats: `PNG`, `JPEG`, `TIFF` (images are converted to RGB, stripping EXIF metadata)

## Common Runtime Flags

### Streamlit CLI Overrides

```bash
# Custom port
streamlit run app.py --server.port=8080

# Custom bind address
streamlit run app.py --server.address=0.0.0.0

# Override upload limit (MB)
streamlit run app.py --server.maxUploadSize=100
```

### Docker Runtime Options

```bash
# Mount a host directory containing the expected .keras model files
docker run -v /path/to/models:/app/models -p 7860:7860 pathoai:latest

# Pass environment variables or an env file
docker run --env-file .env -p 7860:7860 -p 9090:9090 pathoai:latest

# Set container memory limit
docker run --memory=4g -p 7860:7860 pathoai:latest

# Enable GPU access
docker run --gpus all -p 7860:7860 pathoai:latest
```

## Troubleshooting

### Missing Model Files

If `models/efficientnetv2s_classification.keras` or `models/cianet_segmentation.keras` is missing, `app.py` displays `Kritik Hata: Yapay zeka modelleri bulunamadı` and stops. If models are tracked in Git LFS, check their file sizes (pointer files are smaller than 1 KB) and run `git lfs pull`:

```bash
ls -lh models/
git lfs pull
```

### Insufficient Memory Errors

If `MemoryMonitor` or `ModelManager` raises `InsufficientMemoryError`, lower the input image resolution, raise the container memory limit, or tune memory environment variables:

```bash
export GC_AGGRESSIVENESS=high
export MODEL_CACHE_SIZE=1
```

### Port Already in Use

If port `8501` is occupied, pass a different port to Streamlit:

```bash
streamlit run app.py --server.port=8502
```

If port `9090` is occupied, `start_metrics_server()` logs a warning and the Streamlit app continues running without the `/metrics` server.

### Log Directory Permissions

If `LOG_DIR` is not writable (`PermissionError` or `OSError`), `Config.setup_logging()` falls back to `./logs` inside the repository directory, or to console-only logging if `./logs` also cannot be created.

## Next Steps

- [Architecture Overview](architecture.md)
- [API Reference](api/README.md)
- [Dependencies](dependencies.md)
- [Contributing Guidelines](contributing.md)
- [License](license.md)
