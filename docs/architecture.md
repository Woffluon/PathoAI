# Architecture Overview

PathoAI is a Streamlit application for lung histopathology image analysis. It runs tissue classification (three classes via EfficientNetV2-S) and cell nucleus/contour segmentation (via CIA-Net) on uploaded H&E images, computes morphometric statistics and prediction entropy, and generates downloadable PDF reports.

## System Architecture

The application separates orchestration, UI rendering, image processing, model inference, memory management, and observability into distinct packages.

```mermaid
flowchart TB
    subgraph Presentation["Presentation and Reporting"]
        UI["ui/dashboard.py (Streamlit Panels and Charts)"]
        ReportGen["outputs/report_generator.py (ReportGenerator)"]
    end

    subgraph Application["Application Layer"]
        App["app.py (Entrypoint and Orchestrator)"]
        Perf["core/performance_metrics.py (PerformanceMetrics)"]
    end

    subgraph Analysis["Image Analysis Layer"]
        Preproc["core/analysis/preprocessing.py (ImageValidator, ImageProcessor)"]
        Postproc["core/analysis/postprocessing.py (Watershed, Entropy, Morphometrics)"]
    end

    subgraph Inference["Inference and Model Layer"]
        Classifier["core/inference/classifier.py (Classification and CAM)"]
        Segmenter["core/inference/segmenter.py (CIA-Net Segmentation)"]
        Engine["core/inference/engine.py (InferenceEngine)"]
        ModelMgr["core/models/manager.py (ModelManager and LRU Cache)"]
    end

    subgraph Memory["Memory and Session Layer"]
        MemCfg["core/memory/config.py (MemoryConfig)"]
        MemMon["core/memory/monitor.py (MemoryMonitor)"]
        SessionMgr["core/memory/session_manager.py (SessionManager)"]
        GCMgr["core/memory/gc_manager.py (GarbageCollectionManager)"]
    end

    subgraph Infra["Configuration and Observability"]
        Settings["config/settings.py (Config, Logging, Sentry)"]
        Audit["utils/audit_logger.py (AuditLogger)"]
        Metrics["utils/metrics.py (Prometheus Server)"]
    end

    subgraph Storage["External Resources"]
        Models[("models/*.keras")]
        Logs[("Log Files (app.log, error.log, audit.log)")]
        PDFOut[("PDF Byte Output")]
    end

    App <--> UI
    App --> Perf
    App --> Preproc
    App --> Classifier
    App --> Segmenter
    App --> Postproc
    App --> ReportGen
    App --> MemCfg
    App --> MemMon
    App --> SessionMgr
    App --> Settings
    App --> Audit
    App --> Metrics

    Classifier --> Engine
    Classifier --> Metrics
    Segmenter --> Engine
    App --> ModelMgr

    Engine --> ModelMgr
    Engine --> MemMon
    Engine --> GCMgr

    Preproc --> GCMgr
    Postproc --> GCMgr

    ModelMgr --> MemMon
    ModelMgr --> Models

    MemMon --> ModelMgr
    MemMon --> SessionMgr

    ReportGen --> PDFOut
    Settings --> Logs
```

## Layer and Module Boundaries

### Presentation and Reporting

`ui/dashboard.py` renders the Streamlit interface, including custom CSS (`render_css`), header branding (`render_header`), disease lookup (`get_disease_info`, `get_disease_info_cached`), heatmap overlays (`apply_heatmap_overlay`), and the two result panels (`render_classification_panel` and `render_segmentation_panel`). `ui/dashboard.py` does not run inference or trigger report downloads directly; `app.py` supplies the computed arrays and DataFrames to it.

`outputs/report_generator.py` builds PDF clinical reports in memory via `FPDF`. When the user requests a report in `app.py`, `ReportGenerator.create_report` writes temporary JPEG overlays (original H&E image, Grad-CAM/CAM overlay, and green segmentation mask overlay) inside a `tempfile.TemporaryDirectory`, formats diagnosis and morphometric averages, and returns the PDF bytes.

### Application Orchestration

`app.py` is the single runtime entrypoint. It initializes logging, Sentry, Prometheus metrics, memory management, and Streamlit session state, then drives image validation, cached preprocessing, concurrent or sequential inference, postprocessing, dashboard rendering, and PDF report creation.

`core/performance_metrics.py` defines the `PerformanceMetrics` dataclass used inside `app.py` (`_perform_analysis`) to track step timings, peak RSS memory, memory delta, parallel execution status, and Grad-CAM status.

### Image Processing and Analysis

`core/analysis/__init__.py` combines `PreprocessingImageProcessor` (`core/analysis/preprocessing.py`) and `PostprocessingImageProcessor` (`core/analysis/postprocessing.py`) into a unified `ImageProcessor` class and re-exports `ImageValidator`.

The preprocessing module handles security validation (`ImageValidator.validate_image`), aspect-preserving downsampling (`smart_resize`), and H&E stain normalization (`macenko_normalize`). It also defines `load_image_mmap`, `generate_tiles`, `normalize_inplace`, `convert_colorspace_inplace`, `resize_inplace`, `cleanup_mmap`, and `process_with_cleanup`, though `app.py` currently decodes uploaded bytes in memory with OpenCV and only calls `smart_resize` and `macenko_normalize`.

The postprocessing module computes cell instance masks (`adaptive_watershed`), pixel-wise Shannon entropy maps (`calculate_entropy`), and per-cell geometric measurements (`calculate_morphometrics`).

For class and method signatures, see [core.analysis](api/core/analysis.md).

### Inference and Model Lifecycle

`app.py` calls `predict_classification` and `generate_gradcam` (`core/inference/classifier.py`) and `predict_segmentation` (`core/inference/segmenter.py`), passing the `InferenceEngine` (`core/inference/engine.py`) instance into those functions. Each prediction function acquires a loaded Keras model through `engine.inference_context(model_name)`.

`InferenceEngine` wraps `ModelManager` (`core/models/manager.py`), optional `MemoryMonitor` profiling, and `GarbageCollectionManager`. After every `inference_context`, `predict_with_cleanup`, or `predict_tiles` call exits, `InferenceEngine._cleanup_tensorflow_session` clears the Keras backend session, resets the TensorFlow default graph if available, resets GPU memory stats when GPUs are present, and runs generation-2 garbage collection.

`ModelManager` is a thread-safe singleton using an `OrderedDict` LRU cache (default capacity 2, matching the two configured models: `classifier` and `segmenter`). It lazily imports TensorFlow, enables XLA JIT compilation (`tf.config.optimizer.set_jit(True)`), enables `mixed_float16` policy when GPUs are detected, loads `.keras` files with `compile=False` on first request, and runs a dummy `(1, 224, 224, 3)` warmup pass.

For inference API details, see [core.inference](api/core/inference.md) and [API Reference](api/README.md).

### Memory and Session Management

`core/memory/` contains four components:

- `MemoryConfig` (`core/memory/config.py`) loads limits and thresholds from environment variables (`MemoryConfig.from_env`) and validates them (`validate`). Defaults are mirrored in `core/defaults.py` (`MemoryManagementDefaults`).
- `MemoryMonitor` (`core/memory/monitor.py`) tracks process RSS/VMS via `psutil`, estimates Python heap size, queries TensorFlow GPU memory if present, runs a background monitoring thread, enforces pre-operation memory checks (`check_and_reject_if_insufficient`), triggers proactive GC (`check_and_trigger_proactive_gc`), and executes registered emergency cleanup callbacks inside `handle_oom`.
- `SessionManager` (`core/memory/session_manager.py`) stores per-session dictionaries in a thread-safe `OrderedDict`, tracks last access timestamps, optionally PNG-compresses NumPy arrays and PIL images, selectively drops large objects on reset (`reset_session`), enforces total session memory limits, and runs a daemon `threading.Timer` every 5 minutes to purge inactive sessions.
- `GarbageCollectionManager` (`core/memory/gc_manager.py`) configures Python GC generation thresholds (`low`, `moderate`, `high`) and collects with timing statistics (`collect_with_stats`).

For memory management APIs, see [core.memory](api/core/memory.md).

### Configuration, Logging, and Monitoring

`config/settings.py` defines `Config`, `JSONFormatter`, `SecurityError`, `ModelIntegrityError`, and `ImageValidationError` (note that `core/exceptions.py` defines a separate `PathoAIException` hierarchy, including its own `ImageValidationError` and `ModelIntegrityError`).

`utils/audit_logger.py` exposes `AuditLogger` static methods writing to a non-propagating `"audit"` logger for upload, analysis start, analysis completion, and report download events.

`utils/metrics.py` defines Prometheus counters, gauges, and histograms and starts a Flask HTTP server on port `9090` (`GET /metrics`) in a daemon thread.

## End-to-End Request and Analysis Flow

### Startup and Session Lifecycle

When `app.py` (`main()`) runs:

1. `Config.setup_logging()` configures the root logger (console handler plus rotating `app.log`, `error.log`, and daily `audit.log` files if writable) and `Config.setup_sentry()` initializes Sentry if `SENTRY_DSN` is set.
2. `start_metrics_server(port=9090)` starts the background Flask `/metrics` endpoint once per process.
3. `render_css_cached()` injects dashboard CSS via `@st.cache_data`.
4. `initialize_session()` assigns a `secrets.token_urlsafe(32)` session ID and timestamps, calls `initialize_memory_management()` to create module-level singletons (`_memory_config`, `_memory_monitor`, `_session_manager`, `ModelManager.get_instance`), registers `model_manager.clear_cache` and `_session_manager.cleanup_all_sessions` as emergency cleanup callbacks on `_memory_monitor`, and starts both the `MemoryMonitor` background thread and the `SessionManager` cleanup timer.
5. `check_session_timeout()` compares inactivity against `Config.SESSION_TIMEOUT_SECONDS` (1800 seconds). Expired sessions call `_session_manager.reset_session`, clear `st.session_state`, and stop execution.
6. `check_and_download_models()` verifies that `Config.CLS_MODEL_PATH` and `Config.SEG_MODEL_PATH` exist on disk (it does not download models). `get_inference_engine()` (`@st.cache_resource`) then initializes `InferenceEngine` backed by the `ModelManager` singleton.

### Validation, Preprocessing, and Execution

`app.py` always runs both classification and segmentation for an uploaded image; there is no UI toggle to run one task without the other or to disable parallel execution manually.

```mermaid
sequenceDiagram
    participant User
    participant Dashboard as ui/dashboard.py
    participant App as app.py
    participant Preproc as ImageValidator / ImageProcessor
    participant Classifier as classifier.py
    participant Segmenter as segmenter.py
    participant Engine as InferenceEngine
    participant ModelMgr as ModelManager
    participant Postproc as Postprocessing
    participant ReportGen as ReportGenerator

    User->>Dashboard: Upload image and click start
    Dashboard->>App: Trigger analysis flow
    App->>Preproc: validate_image(uploaded_bytes)
    App->>Preproc: preprocess_image (smart_resize, optional macenko_normalize)
    App->>App: Memory check and proactive GC (85%)

    alt Parallel execution succeeds (ThreadPoolExecutor, 30s timeout)
        par Classification thread
            App->>Classifier: predict_classification(proc_img, engine)
            Classifier->>Engine: inference_context("classifier")
            Engine->>ModelMgr: get_model("classifier")
            ModelMgr-->>Engine: Loaded EfficientNetV2-S
            Classifier->>Classifier: Resize 224x224 and predict
            Engine->>Engine: _cleanup_tensorflow_session()
            opt enable_gradcam is True
                App->>ModelMgr: get_model("classifier")
                App->>Classifier: generate_gradcam(tensor, class_idx, model)
            end
        and Segmentation thread
            App->>Segmenter: predict_segmentation(proc_img, engine)
            Segmenter->>Engine: inference_context("segmenter")
            Engine->>ModelMgr: get_model("segmenter")
            ModelMgr-->>Engine: Loaded CIA-Net
            Segmenter->>Segmenter: Resize 224x224, scale /255, predict, upscale
            Engine->>Engine: _cleanup_tensorflow_session()
            App->>Postproc: adaptive_watershed(nuc_map, con_map)
            App->>Postproc: calculate_entropy(nuc_map)
        end
    else Parallel timeout or runtime failure
        App->>App: Fall back to run_sequential_analysis
    end

    App->>Postproc: calculate_morphometrics(mask)
    App->>App: Convert pixels to microns using mpp
    App->>Dashboard: render_classification_panel and render_segmentation_panel
    Dashboard-->>User: Display diagnosis, heatmaps, masks, and charts

    opt User generates and downloads PDF report
        User->>App: Click PDF report button
        App->>ReportGen: create_report(...)
        ReportGen-->>App: PDF bytes
        User->>App: Download report
        App->>App: AuditLogger.log_report_download and cleanup_sensitive_data()
    end
```

### Processing Details

`preprocess_image` (`@st.cache_data`) decodes raw bytes with `cv2.imdecode`, calls `ImageProcessor.smart_resize(img_rgb, max_dim=2048)` with `cv2.INTER_AREA`, and runs `ImageProcessor.macenko_normalize` when the sidebar checkbox `use_norm` is enabled. `macenko_normalize` downsamples to `Config.MACENKO_DOWNSAMPLE_MAX` (`1024`), converts RGB to optical density with `Io = 240`, filters pixels with all channels above `beta = 0.15`, runs eigendecomposition (`np.linalg.eigh`) on the OD covariance matrix, finds stain angle percentiles (`alpha = 1.0`), solves least-squares stain concentrations against the fixed reference matrix `HER`, reconstructs the normalized image, upscales back to the resized dimensions if downsampled, and triggers generation-0 GC. If fewer than 10 pixels pass the `beta` filter or an exception occurs, it returns the input image unchanged.

`predict_classification` resizes the image to `(224, 224)`, casts to `float32` without `/ 255.0` scaling, runs prediction, and increments `MODEL_PREDICTIONS`. When `enable_gradcam` is checked, `run_classification` acquires the classifier model again and calls `generate_gradcam`. That function locates the nested backbone layer (`efficientnet` or `resnet`) and target conv layer (`top_activation`, `top_conv`, `conv5_block3_out`, `post_swish`, or the last 4D output layer), extracts feature maps, and multiplies them by the final `Dense` layer weights for `class_idx` (weight-based CAM rather than `tf.GradientTape` gradients). If that fails, `_activation_based_cam` averages feature activations across channels; if that also fails or `enable_gradcam` is `False`, it returns zeros.

`predict_segmentation` resizes the image to `(224, 224)`, divides by `255.0`, runs CIA-Net to obtain nucleus and contour probability maps (`preds[0]`, `preds[1]`), computes `seg_confidence` as the mean nucleus probability where `nuc_prob > 0.5`, and resizes both maps back to `(w_orig, h_orig)`. `run_segmentation` then passes both maps to `adaptive_watershed`, which thresholds `pred_nuc > 0.4` and `pred_con > 0.3`, subtracts contours from nuclei, opens with a `3x3` kernel, computes `distance_transform_edt`, finds local maxima (`peak_local_max` with `5x5` footprint and `min_distance=5`), labels seed markers, and runs `skimage.segmentation.watershed(-distance, markers, mask=nuc_mask)`. `calculate_entropy` clips `nuc_map` to `[1e-7, 1 - 1e-7]` and computes binary Shannon entropy. In `_perform_analysis`, `calculate_morphometrics` extracts `regionprops` for cells with `area >= 30` and `perimeter > 0`, and `app.py` converts `Area` and `Perimeter` to microns using the sidebar `mpp` value (default `0.25`).

## Memory Management and Cleanup

PathoAI uses four cleanup mechanisms across the request lifecycle:

1. `ModelManager` maintains an LRU cache holding at most `model_cache_size` models (default `2`, configurable via `MODEL_CACHE_SIZE`). When full, loading another model pops the least recently used entry and calls `gc.collect()`. Before loading a model from disk, `ModelManager._load_model` checks for `1500.0` MB of available system RAM via `MemoryMonitor.check_memory_available`.
2. `InferenceEngine` finishes every `inference_context`, `predict_with_cleanup`, or `predict_tiles` block with `_cleanup_tensorflow_session()`, clearing the Keras session, resetting the default graph, resetting GPU memory stats if available, and running `GarbageCollectionManager.collect_with_stats(generation=2)`.
3. `MemoryMonitor` guards `_perform_analysis` before execution and on failure. `app.py` estimates `img_rgb.nbytes * 3 + 500` MB via `check_and_reject_if_insufficient` and triggers proactive generation-2 GC if process memory reaches `85.0%` (the default `MemoryConfig.memory_warning_threshold` is `90.0%`, while the sidebar warns at `> 80%`). `_perform_analysis` runs inside `with _memory_monitor.handle_oom("clinical_analysis"):`, which on `MemoryError` invokes `trigger_emergency_cleanup()` (calling `model_manager.clear_cache` and `_session_manager.cleanup_all_sessions`, then `gc.collect(2)`).
4. `SessionManager` cleans up inactive sessions every 5 minutes in the background and supports selective cleanup (`reset_session`) on timeout. When the user downloads a PDF report, `on_report_download` writes an audit entry and calls `cleanup_sensitive_data()` to clear `uploaded_bytes`, `pdf_bytes`, and `analysis_results` in both `_session_manager` and `st.session_state`.

## Security, Observability, and Deployment

### Input Validation and Data Privacy

`ImageValidator.validate_image` enforces `Config.MAX_FILE_SIZE` (50 MB), PIL format verification (`img.verify()`), `Config.ALLOWED_FORMATS` (`PNG`, `JPEG`, `TIFF`), and `Config.MAX_PIXELS` (`10000 * 10000`, 100 megapixels). Calling `img.convert("RGB")` strips EXIF metadata before processing.

`Config.ALLOWED_ORIGINS` defines a CORS origin list in `config/settings.py`. `Config._sentry_before_send` scrubs common patient PII keys (`patient_name`, `patient_id`, `ssn`, `dob`, `email`, etc.), redacts `request.data`, and deletes image payload keys (`image`, `uploaded_bytes`, `file_bytes`, etc.) before sending events to Sentry, while preserving `session_id`, `error_id`, and `request_id`.

### Model Files and Integrity Status

`Config.CLS_MODEL_PATH` and `Config.SEG_MODEL_PATH` expect `models/efficientnetv2s_classification.keras` and `models/cianet_segmentation.keras`, and `Config.MODEL_CHECKSUMS` stores SHA256 hashes for those filenames. However, `ModelManager` currently checks only `os.path.exists(model_path)` and does not compute or verify SHA256 checksums at runtime. In addition, `Dockerfile` validates file existence and size (`> 1024` bytes to reject Git LFS pointers) against `models/effnetv2s_best.keras` and `models/cia_net_final_sota.keras`, which do not match the filenames in `Config`.

### Logging, Audit Trail, and Prometheus Metrics

`Config.setup_logging()` creates a console handler (level from `LOG_LEVEL`, default `INFO`), `app.log` (`DEBUG`, 10 MB x 5 rotations), and `error.log` (`ERROR`, 10 MB x 5 rotations) under `Config.LOG_DIR` (defaults to `/tmp/pathoai` when `/tmp` exists, otherwise `./logs`, falling back to `<BASE_DIR>/logs`). Setting `LOG_JSON_FORMAT=true` switches formatting to `JSONFormatter`.

`AuditLogger` writes `image_upload`, `analysis_start`, `analysis_complete`, and `report_download` events to the `"audit"` logger (`audit.log`, daily midnight rotation, 90-day retention).

`utils/metrics.py` exposes `/metrics` on port `9090`. At runtime, `app.py` increments `pathoai_requests_total` (`REQUEST_COUNT`) and `pathoai_errors_total` (`ERROR_COUNT`), `classifier.py` increments `pathoai_predictions_total` (`MODEL_PREDICTIONS`), and the `/metrics` handler updates `pathoai_memory_bytes` (`MEMORY_USAGE`). `INFERENCE_DURATION` (`track_inference_time`) and `ACTIVE_SESSIONS` are defined in `utils/metrics.py` but are not wired into `app.py` or `InferenceEngine`.

### Container Deployment

`Dockerfile` uses a two-stage `python:3.10-slim` build: the builder stage builds wheels from `requirements/base.txt` and `requirements/production.txt`, and the runtime stage installs those wheels, creates a non-root `pathoai` user (UID 1000), exposes port `7860`, checks `http://localhost:7860/_stcore/health`, and launches `streamlit run app.py --server.port=7860 --server.address=0.0.0.0`.

## Related Documentation

- [API Reference](api/README.md)
- [core.inference](api/core/inference.md)
- [core.analysis](api/core/analysis.md)
- [core.memory](api/core/memory.md)
