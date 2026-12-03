# API Reference

This section documents the public Python APIs in PathoAI.

## Documentation Coverage

Detailed API reference pages exist for the three main `core` processing subpackages:

- [core.inference](core/inference.md): `InferenceEngine`, classification, segmentation, and CAM heatmap generation
- [core.analysis](core/analysis.md): `ImageValidator` and `ImageProcessor` (preprocessing and postprocessing)
- [core.memory](core/memory.md): `MemoryMonitor`, `MemoryMetrics`, `MemoryConfig`, `SessionManager`, `SessionData`, and `GarbageCollectionManager`

Other packages and modules exist in the repository without dedicated Markdown pages yet. Their source files and public exports are indexed below.

## Module Organization

### Core Package (`core/`)

Top-level re-exports in `core/__init__.py` (`__all__`): `InferenceEngine`, `ImageProcessor`, `ImageValidator`, `MemoryMonitor`, `MemoryConfig`, `SessionManager`, `GarbageCollectionManager`, `ModelManager`, `PerformanceMetrics`, and the custom exceptions listed under `core/exceptions.py`.

#### Documented Subpackages

- [core.inference](core/inference.md) (`core/inference/`)
  - `InferenceEngine` (`core/inference/engine.py`, re-exported by `core.inference`): Inference wrapper with TensorFlow session cleanup and tile streaming
  - `predict_classification()` (`core/inference/classifier.py`): Tissue classification into Benign, Adenocarcinoma, or Squamous Cell Carcinoma
  - `generate_gradcam()` (`core/inference/classifier.py`): Class activation map generation with activation-based fallback
  - `predict_segmentation()` (`core/inference/segmenter.py`): Nucleus and contour probability map prediction

- [core.analysis](core/analysis.md) (`core/analysis/`)
  - `ImageValidator` (`core/analysis/preprocessing.py`, re-exported by `core.analysis`): Image byte validation and RGB conversion
  - `ImageProcessor` (`core/analysis/__init__.py`): Unified class combining preprocessing (`core/analysis/preprocessing.py`) and postprocessing (`core/analysis/postprocessing.py`) static methods

- [core.memory](core/memory.md) (`core/memory/`)
  - `MemoryMonitor`, `MemoryMetrics` (`core/memory/monitor.py`)
  - `MemoryConfig`, `ConfigurationError` (`core/memory/config.py`)
  - `SessionManager`, `SessionData` (`core/memory/session_manager.py`)
  - `GarbageCollectionManager`, `GCThresholds`, `AggressivenessLevel` (`core/memory/gc_manager.py`)

#### Undocumented Core Modules (Source Index)

- `core.models` (`core/models/manager.py`, no dedicated API page)
  - `ModelManager`: Singleton model loader with lazy TensorFlow import, LRU cache, XLA JIT / mixed precision setup, and dummy-input warm-up
  - `ModelContext`: Context manager returned by `ModelManager.get_model()`
  - Local exceptions in `core/models/manager.py`: `MemoryManagementError`, `InsufficientMemoryError`, `ModelNotFoundError`, `ModelLoadError`

- `core.exceptions` (`core/exceptions.py`, no dedicated API page)
  - `PathoAIException`: Base exception for application errors
  - Direct subclasses: `MemoryManagementError`, `ImageValidationError`, `ImageProcessingError`, `InferenceError`
  - `MemoryManagementError` subclasses: `InsufficientMemoryError`, `EmergencyCleanupError`, `SessionExpiredError`, `ModelNotFoundError`, `ModelLoadError`, `ModelIntegrityError`, `ConfigurationError`

- `core.defaults` (`core/defaults.py`, no dedicated API page)
  - `MemoryManagementDefaults`, `DEFAULT_VALUES`: Default parameter values for model caching, image processing, sessions, monitoring, GC, and logging
  - Helper functions: `get_default_value()`, `merge_with_defaults()`, `validate_parameter_value()`, `get_parameter_description()`

- `core.performance_metrics` (`core/performance_metrics.py`, no dedicated API page)
  - `PerformanceMetrics`: Dataclass tracking stage timings (`preprocessing_time`, `classification_time`, `segmentation_time`, `postprocessing_time`, `total_time`), memory (`peak_memory_mb`, `memory_delta_mb`), and flags (`cache_hit`, `parallel_execution`, `gradcam_enabled`), with `log_summary()` and `to_dict()`

### Configuration Package (`config/`)

No dedicated API page. Defined in `config/settings.py` and re-exported in `config/__init__.py`:

- `Config`: Class-level constants for upload limits (`MAX_FILE_SIZE`, `MAX_PIXELS`, `ALLOWED_FORMATS`), model paths (`CLS_MODEL_PATH`, `SEG_MODEL_PATH`), checksums (`MODEL_CHECKSUMS`), thresholds (`NUC_THRESHOLD`, `CON_THRESHOLD`), logging (`setup_logging()`), and Sentry (`setup_sentry()`)
- `JSONFormatter`: Structured JSON `logging.Formatter`
- Security exceptions in `config/settings.py`: `SecurityError`, `ModelIntegrityError(SecurityError)`, `ImageValidationError(ValueError)`

### UI Package (`ui/`)

No dedicated API page. Defined in `ui/dashboard.py` and re-exported in `ui/__init__.py`:

- `render_header()`, `render_css()`
- `render_classification_panel()`, `render_segmentation_panel()`, `render_metric_card()`
- `apply_heatmap_overlay()`, `get_disease_info()`, `get_disease_info_cached()`

### Outputs Package (`outputs/`)

No dedicated API page. Defined in `outputs/report_generator.py` and re-exported in `outputs/__init__.py`:

- `ReportGenerator`: Static `create_report()` method generating PDF reports
- `PDFReport`: `FPDF` subclass with report header and footer layout

### Utils Package (`utils/`)

No dedicated API page. Exported in `utils/__init__.py`:

- `AuditLogger` (`utils/audit_logger.py`): Static compliance logging methods (`log_image_upload()`, `log_analysis_start()`, `log_analysis_complete()`, `log_report_download()`)
- `utils/metrics.py`: Prometheus metrics (`REQUEST_COUNT`, `INFERENCE_DURATION`, `ERROR_COUNT`, `MEMORY_USAGE`, `ACTIVE_SESSIONS`, `MODEL_PREDICTIONS`) and helpers (`track_inference_time()`, `update_memory_metrics()`, `start_metrics_server()`)

## Quick Reference

### Load Models and Run Inference

```python
import numpy as np
from core import InferenceEngine, MemoryConfig, MemoryMonitor, ModelManager
from core.inference.classifier import generate_gradcam, predict_classification
from core.inference.segmenter import predict_segmentation

config = MemoryConfig.from_env()
config.model_paths = {
    "classifier": "./models/efficientnetv2s_classification.keras",
    "segmenter": "./models/cianet_segmentation.keras",
}
monitor = MemoryMonitor(config=config)
manager = ModelManager.get_instance(config=config, memory_monitor=monitor)
engine = InferenceEngine(model_manager=manager, memory_monitor=monitor)

img = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)

# Classification
class_idx, cls_conf, img_tensor = predict_classification(img, engine=engine)

# CAM heatmap
with engine.model_manager.get_model("classifier") as model:
    heatmap = generate_gradcam(img_tensor, class_idx, model)

# Segmentation
nuc_prob, con_prob, seg_conf = predict_segmentation(img, engine=engine)
```

### Validate and Preprocess Images

```python
import numpy as np
from core.analysis import ImageProcessor, ImageValidator

with open("sample.png", "rb") as f:
    file_bytes = f.read()

img = ImageValidator.validate_image(file_bytes)
img_array = np.array(img)

resized, scale = ImageProcessor.smart_resize(img_array, max_dim=2048)
normalized = ImageProcessor.macenko_normalize(resized)
```

### Monitor Memory Usage

```python
from core.memory import MemoryConfig, MemoryMonitor

config = MemoryConfig.from_env()
monitor = MemoryMonitor(config)

metrics = monitor.get_current_metrics()
print(f"Process RSS: {metrics.rss_mb:.1f} MB ({metrics.percent:.1f}%)")

if monitor.check_memory_available(required_mb=1500):
    pass
```

### Manage Sessions

```python
from core.memory import SessionManager

manager = SessionManager(timeout_minutes=30, max_total_memory_gb=2.0)

manager.store_result("session_1", "diagnosis", "Benign")
value = manager.get_result("session_1", "diagnosis")

cleaned = manager.cleanup_inactive_sessions()
```

### Track Prometheus Metrics

```python
from utils.metrics import track_inference_time, update_memory_metrics

@track_inference_time("classification")
def run_classification(model, img_batch):
    return model.predict(img_batch, verbose=0)

update_memory_metrics()
```

### Log Audit Events

```python
from utils.audit_logger import AuditLogger

AuditLogger.log_image_upload(
    session_id="abc123",
    filename="sample.png",
    file_size=1024000,
)

AuditLogger.log_analysis_complete(
    session_id="abc123",
    diagnosis="Benign (Normal Doku)",
    confidence=0.95,
)
```

## Common Type Aliases

Type annotations across `core/` use `numpy.typing.NDArray`:

```python
from typing import Tuple
import numpy as np
from numpy.typing import NDArray

ImageArray = NDArray[np.uint8]
FloatArray = NDArray[np.float32]

ClassificationResult = Tuple[int, float, NDArray[np.float32]]
SegmentationResult = Tuple[NDArray[np.float32], NDArray[np.float32], float]
```

## Error Handling

```python
from core.exceptions import (
    ImageValidationError,
    InferenceError,
    InsufficientMemoryError,
    ModelNotFoundError,
)
from core.analysis import ImageValidator
from core.inference.classifier import predict_classification

try:
    img = ImageValidator.validate_image(file_bytes)
except ImageValidationError as e:
    print(f"Invalid image: {e}")

try:
    result = predict_classification(img_array, engine=engine)
except InferenceError as e:
    print(f"Inference failed: {e}")
except InsufficientMemoryError as e:
    print(f"Not enough memory: {e}")
except ModelNotFoundError as e:
    print(f"Model missing: {e}")
```

## Module Index

Documented pages:

- [core.inference](core/inference.md)
- [core.analysis](core/analysis.md)
- [core.memory](core/memory.md)

Source-only modules (no dedicated API page):

- `core/models/manager.py` (`ModelManager`, `ModelContext`)
- `core/exceptions.py` (`PathoAIException` hierarchy)
- `core/defaults.py` (`MemoryManagementDefaults` and helpers)
- `core/performance_metrics.py` (`PerformanceMetrics`)
- `config/settings.py` (`Config`, `JSONFormatter`, security exceptions)
- `ui/dashboard.py` (Streamlit dashboard rendering helpers)
- `outputs/report_generator.py` (`ReportGenerator`, `PDFReport`)
- `utils/audit_logger.py` (`AuditLogger`)
- `utils/metrics.py` (Prometheus metrics and HTTP endpoint)

For system architecture details, see the [Architecture Overview](../architecture.md).
