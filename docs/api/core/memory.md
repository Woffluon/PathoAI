# core.memory - Memory Management

The `core.memory` package provides memory monitoring, configuration, session state storage with LRU ordering and timeout cleanup, and garbage collection tuning.

## Exports

`core/memory/__init__.py` exports four classes in `__all__`:

- `MemoryMonitor` (`core/memory/monitor.py`)
- `MemoryConfig` (`core/memory/config.py`)
- `SessionManager` (`core/memory/session_manager.py`)
- `GarbageCollectionManager` (`core/memory/gc_manager.py`)

## MemoryMonitor

**Class**: `core.memory.monitor.MemoryMonitor` (re-exported as `core.memory.MemoryMonitor`)

Tracks process, Python heap, and GPU memory usage; provides memory availability checks, profiling context managers, OOM handling, and background threshold monitoring.

### Constructor

```python
def __init__(
    self,
    config: Optional[MemoryConfig] = None,
    warning_threshold_percent: Optional[float] = None,
    sampling_interval_sec: Optional[float] = None,
)
```

**Parameters**:
- `config` (`Optional[MemoryConfig]`): Memory configuration. Uses `MemoryConfig()` if `None`.
- `warning_threshold_percent` (`Optional[float]`): Overrides `config.memory_warning_threshold` when truthy (`warning_threshold_percent or self.config.memory_warning_threshold`).
- `sampling_interval_sec` (`Optional[float]`): Overrides `config.monitoring_interval_sec` when truthy (`sampling_interval_sec or self.config.monitoring_interval_sec`).

**Example**:
```python
from core.memory import MemoryConfig, MemoryMonitor

config = MemoryConfig.from_env()
monitor = MemoryMonitor(config=config)
```

**Source**: `core/memory/monitor.py:178-230`

### Supporting Dataclass: MemoryMetrics

**Class**: `core.memory.monitor.MemoryMetrics`

Snapshot returned by `MemoryMonitor.get_current_metrics()`.

**Fields**:
- `timestamp` (`datetime`)
- `rss_mb` (`float`): Process Resident Set Size in MB
- `vms_mb` (`float`): Process Virtual Memory Size in MB
- `percent` (`float`): Process system memory percentage from `psutil.Process.memory_percent()`
- `heap_mb` (`float`): Estimated Python heap size in MB (sampled from the first 1000 GC-tracked objects)
- `objects_count` (`int`): Count of objects returned by `gc.get_objects()`
- `gpu_allocated_mb` (`Optional[float] = None`): Current TensorFlow GPU memory in MB, if GPU is available
- `gpu_reserved_mb` (`Optional[float] = None`): Peak TensorFlow GPU memory in MB, if GPU is available
- `gpu_free_mb` (`Optional[float] = None`): Set to `0.0` when TensorFlow GPU stats are read (TensorFlow does not expose free GPU memory directly)
- `gc_collections` (`Dict[int, int]`): Current `gc.get_count()` values keyed by generation (`0`, `1`, `2`)
- `model_cache_size` (`int = 0`)
- `active_sessions` (`int = 0`)
- `total_session_memory_mb` (`float = 0.0`)

**Method**:
- `to_dict(self) -> Dict[str, Any]`: Converts metrics to a dictionary with byte-scaled values (`memory_rss_bytes`, `memory_vms_bytes`, `memory_heap_bytes`, `session_memory_bytes`, and optional `gpu_*_bytes`).

**Source**: `core/memory/monitor.py:115-167`

### Methods

#### get_process_memory, get_python_memory, get_gpu_memory

```python
def get_process_memory(self) -> Dict[str, float]
def get_python_memory(self) -> Dict[str, float]
def get_gpu_memory(self) -> Optional[Dict[str, float]]
```

- `get_process_memory()` returns `{"rss_mb": ..., "vms_mb": ..., "percent": ...}` (or `0.0` values on `psutil.NoSuchProcess` / `psutil.AccessDenied`).
- `get_python_memory()` returns `{"heap_mb": ..., "objects_count": ...}`.
- `get_gpu_memory()` returns `{"allocated_mb": ..., "reserved_mb": ..., "free_mb": ...}` or `None` when TensorFlow or a GPU is unavailable.

**Source**: `core/memory/monitor.py:232-329`

#### get_current_metrics

```python
def get_current_metrics(
    self,
    model_cache_size: int = 0,
    active_sessions: int = 0,
    total_session_memory_mb: float = 0.0,
) -> MemoryMetrics
```

Collect a `MemoryMetrics` snapshot combining process, Python heap, GPU, and application counts.

**Example**:
```python
metrics = monitor.get_current_metrics()
print(f"RSS: {metrics.rss_mb:.1f} MB ({metrics.percent:.1f}%)")
print(f"Python objects: {metrics.objects_count}")
```

**Source**: `core/memory/monitor.py:331-374`

#### check_memory_available

```python
def check_memory_available(self, required_mb: float) -> bool
```

Check whether `psutil.virtual_memory().available` (in MB) is greater than or equal to `required_mb`. Returns `False` if available memory is lower or if querying memory fails; does not raise an exception.

**Parameters**:
- `required_mb` (`float`): Required memory in MB.

**Returns**:
- `bool`: `True` if available memory is at least `required_mb`, `False` otherwise.

**Source**: `core/memory/monitor.py:376-391`

#### check_and_reject_if_insufficient

```python
def check_and_reject_if_insufficient(
    self,
    required_mb: float,
    operation_name: str = "operation",
    suggest_resolution: bool = True,
) -> None
```

Verify available system memory and raise `core.exceptions.InsufficientMemoryError` when available memory is below `required_mb`.

**Parameters**:
- `required_mb` (`float`): Required memory in MB.
- `operation_name` (`str`): Label logged in warning context and used for suggestions. Default: `"operation"`.
- `suggest_resolution` (`bool`): Appends resolution hints to the exception message when `True`. Default: `True`.

**Raises**:
- `core.exceptions.InsufficientMemoryError`: When `available_mb < required_mb`.

**Source**: `core/memory/monitor.py:393-469`

#### get_available_memory_mb

```python
def get_available_memory_mb(self) -> float
```

Return currently available virtual memory in MB, or `0.0` if `psutil.virtual_memory()` fails.

**Source**: `core/memory/monitor.py:471-482`

#### register_cleanup_callback and trigger_emergency_cleanup

```python
def register_cleanup_callback(self, callback: Callable[[], None]) -> None
def trigger_emergency_cleanup(self) -> None
```

Register cleanup callbacks invoked during `trigger_emergency_cleanup()`. If a callback returns a `dict`, `models_unloaded` and `sessions_cleaned` counts are summed for logging. Runs `gc.collect(2)` after callbacks.

**Raises**:
- `core.exceptions.EmergencyCleanupError`: Raised by `trigger_emergency_cleanup()` if one or more callbacks failed and `memory_before - memory_after <= 0`.

**Source**: `core/memory/monitor.py:484-579`

#### profile_memory and handle_oom

```python
@contextmanager
def profile_memory(self, operation_name: str)

@contextmanager
def handle_oom(self, operation_name: str = "operation")
```

- `profile_memory(operation_name)` logs `memory_delta_mb` and `duration_sec`, and appends to internal history when `config.enable_profiling` is `True`.
- `handle_oom(operation_name)` catches `MemoryError`, invokes `trigger_emergency_cleanup()`, and re-raises `MemoryError` (or `EmergencyCleanupError` if emergency cleanup fails).

**Source**: `core/memory/monitor.py:581-687`

#### check_and_trigger_proactive_gc

```python
def check_and_trigger_proactive_gc(self, threshold_percent: float = 90.0) -> bool
```

Trigger a full `gc.collect(2)` when process memory percentage is at or above `threshold_percent`. Returns `True` if GC ran, `False` otherwise.

**Source**: `core/memory/monitor.py:720-747`

#### Background Monitoring and Timeline Helpers

- `start_monitoring(self) -> None`: Starts a daemon thread (`"MemoryMonitor"`) polling every `sampling_interval` seconds. Also usable via `with monitor:`.
- `stop_monitoring(self) -> None`: Signals the background thread to stop and joins up to `5.0` seconds.
- `get_metrics_endpoint(self) -> Dict[str, Any]`: Returns `get_current_metrics().to_dict()`.
- `get_profiling_timeline(self) -> list`: Returns a copy of recorded profiling entries when `config.enable_profiling` is `True`, or `[]` otherwise.
- `clear_profiling_history(self) -> None`: Clears stored profiling entries.

**Source**: `core/memory/monitor.py:819-895`

Module-level logging helpers in `core/memory/monitor.py`: `log_memory_warning()` (`48-79`) and `log_emergency_cleanup()` (`82-112`).

## MemoryConfig

**Class**: `core.memory.config.MemoryConfig` (re-exported as `core.memory.MemoryConfig`)

Dataclass holding memory management settings with environment loading and validation.

### Fields and Defaults

| Field | Type | Default | Env Variable in `from_env()` |
| --- | --- | --- | --- |
| `model_cache_size` | `int` | `2` | `MODEL_CACHE_SIZE` |
| `model_paths` | `Dict[str, str]` | `{}` | (set programmatically) |
| `mmap_threshold_pixels` | `int` | `4000000` (`2000 * 2000`) | `MMAP_THRESHOLD_PIXELS` |
| `tile_size` | `Tuple[int, int]` | `(512, 512)` | `TILE_SIZE_HEIGHT`, `TILE_SIZE_WIDTH` |
| `tile_overlap` | `int` | `64` | `TILE_OVERLAP` |
| `session_timeout_minutes` | `int` | `30` | `SESSION_TIMEOUT_MIN` |
| `max_session_memory_gb` | `float` | `10.0` | `MAX_SESSION_MEMORY_GB` |
| `enable_compression` | `bool` | `False` | `ENABLE_COMPRESSION` |
| `memory_warning_threshold` | `float` | `90.0` | `MEMORY_WARNING_THRESHOLD` |
| `monitoring_interval_sec` | `float` | `1.0` | `MONITORING_INTERVAL_SEC` |
| `enable_profiling` | `bool` | `False` | `ENABLE_MEMORY_PROFILING` |
| `gc_aggressiveness` | `str` | `"moderate"` | `GC_AGGRESSIVENESS` |
| `max_peak_memory_gb` | `float` | `1.5` | `MAX_PEAK_MEMORY_GB` |
| `emergency_cleanup_threshold_mb` | `float` | `500.0` | `EMERGENCY_CLEANUP_THRESHOLD_MB` |

### Methods

- `from_env(cls) -> MemoryConfig` (`@classmethod`): Parses environment variables and raises `core.memory.config.ConfigurationError` on invalid numeric values.
- `validate(self) -> None`: Validates all configuration bounds and raises `core.memory.config.ConfigurationError` if any check fails.
- `apply_defaults_on_invalid(self) -> None`: Resets out-of-range `model_cache_size`, `session_timeout_minutes`, `gc_aggressiveness`, or `memory_warning_threshold` to defaults and logs warnings.
- `to_dict(self) -> Dict`: Serializes configuration fields (excluding `model_paths`) into a dictionary.

**Example**:
```python
from core.memory import MemoryConfig

config = MemoryConfig.from_env()
config.validate()
print(f"Warning threshold: {config.memory_warning_threshold}%")
```

**Source**: `core/memory/config.py:16-277`

## SessionManager

**Class**: `core.memory.session_manager.SessionManager` (re-exported as `core.memory.SessionManager`)

Thread-safe per-session key-value store backed by an `OrderedDict[str, SessionData]`, with optional PNG compression for arrays/images, inactivity timeouts, and selective large-object cleanup.

### Supporting Dataclass: SessionData

`core.memory.session_manager.SessionData` stores `session_id`, `last_access`, `data`, `memory_usage_mb`, and `compressed_keys`, with `update_last_access()`, `is_inactive(timeout_minutes)`, and `estimate_memory_usage()` (`core/memory/session_manager.py:29-91`).

### Constructor

```python
def __init__(
    self,
    config: Optional[MemoryConfig] = None,
    timeout_minutes: Optional[int] = None,
    max_total_memory_gb: Optional[float] = None,
)
```

**Parameters**:
- `config` (`Optional[MemoryConfig]`): Memory configuration. Uses `MemoryConfig()` if `None`.
- `timeout_minutes` (`Optional[int]`): Overrides `config.session_timeout_minutes` when truthy.
- `max_total_memory_gb` (`Optional[float]`): Overrides `config.max_session_memory_gb` when truthy.

**Source**: `core/memory/session_manager.py:108-147`

### Methods

#### store_result

```python
def store_result(
    self,
    session_id: str,
    key: str,
    value: Any,
    compress: Optional[bool] = None,
) -> None
```

Store `value` under `(session_id, key)`. Creates `SessionData` automatically if `session_id` does not yet exist, updates `last_access`, moves the session to the end of the LRU order, optionally compresses NumPy arrays (2D, RGB, or RGBA) or PIL images to PNG bytes, and updates `session.memory_usage_mb`.

**Parameters**:
- `session_id` (`str`): Session identifier.
- `key` (`str`): Data key within the session.
- `value` (`Any`): Value to store.
- `compress` (`Optional[bool]`): Overrides `config.enable_compression` when not `None`. Unsupported types are stored uncompressed.

**Source**: `core/memory/session_manager.py:149-210`

#### get_result

```python
def get_result(self, session_id: str, key: str) -> Optional[Any]
```

Retrieve a stored value for `(session_id, key)`. Returns `None` if either `session_id` or `key` is absent. Decompresses PNG-compressed entries into NumPy arrays via `np.array(Image.open(...))`.

**Raises**:
- `ValueError`: If decompression fails or PIL is unavailable for a compressed entry.

**Example**:
```python
from core.memory import SessionManager

manager = SessionManager(timeout_minutes=30, max_total_memory_gb=2.0)
manager.store_result("user_1", "diagnosis", "Benign")
diagnosis = manager.get_result("user_1", "diagnosis")
```

**Source**: `core/memory/session_manager.py:212-247`

#### Memory and Count Inspection

- `get_session_memory_usage(self, session_id: str) -> float`: Estimated memory usage in MB for `session_id` (`0.0` if missing).
- `get_total_memory_usage(self) -> float`: Sum of estimated memory usage across all sessions in MB.
- `get_active_session_count(self) -> int`: Current number of tracked sessions.
- `get_memory_usage_stats(self) -> Dict[str, Any]`: Returns `total_memory_mb`, `max_memory_mb`, `memory_usage_percent`, `session_count`, and per-session `sessions` metadata.

**Source**: `core/memory/session_manager.py:249-286, 742-777`

#### Cleanup and Lifecycle Methods

- `cleanup_inactive_sessions(self) -> int`: Removes sessions inactive longer than `timeout_minutes` and returns the removed count.
- `cleanup_all_sessions(self) -> int`: Clears all sessions and returns the count removed.
- `reset_session(self, session_id: str, preserve_metadata: bool = True) -> None`: Removes large objects (`np.ndarray`, `PIL.Image.Image`, strings/bytes > 1 MB, lists/tuples/dicts > 1 MB or containing `np.ndarray`) from `session_id`. Note: the `preserve_metadata` parameter is accepted in the signature but only large-object removal is implemented.
- `cleanup_session_selective(self, session_id: str) -> float`: Calls `reset_session(session_id, preserve_metadata=True)` and returns estimated MB freed.
- `cleanup_if_memory_exceeded(self) -> bool`: Enforces `max_total_memory_gb` by removing oldest inactive sessions first, then calling `reset_session()` on oldest active sessions until under limit. Returns `True` if cleanup ran, `False` if already within limit.
- `start_background_cleanup(self) -> None` and `stop_background_cleanup(self) -> None`: Manage a recurring daemon `threading.Timer` running every 300 seconds (`_cleanup_interval_sec`). Also supported as a context manager (`with manager:`).

**Source**: `core/memory/session_manager.py:396-740`

## GarbageCollectionManager

**Class**: `core.memory.gc_manager.GarbageCollectionManager` (re-exported as `core.memory.GarbageCollectionManager`)

Configures Python GC thresholds by preset aggressiveness level and records per-collection statistics.

### Threshold Presets

Defined in `GarbageCollectionManager.THRESHOLDS` using `GCThresholds(gen0, gen1, gen2)`:

- `"low"`: `GCThresholds(gen0=1000, gen1=15, gen2=15)`
- `"moderate"`: `GCThresholds(gen0=700, gen1=10, gen2=10)`
- `"high"`: `GCThresholds(gen0=400, gen1=5, gen2=5)`

### Constructor

```python
def __init__(self, aggressiveness: AggressivenessLevel = "moderate")
```

**Parameters**:
- `aggressiveness` (`Literal["low", "moderate", "high"]`): Preset threshold profile. Default: `"moderate"`.

**Raises**:
- `ValueError`: If `aggressiveness` is not in `{"low", "moderate", "high"}`.

**Source**: `core/memory/gc_manager.py:49-74`

### Methods

#### configure_gc

```python
def configure_gc(self) -> None
```

Calls `gc.enable()` and `gc.set_threshold(gen0, gen1, gen2)` for the configured `aggressiveness`.

**Source**: `core/memory/gc_manager.py:76-101`

#### collect_with_stats

```python
def collect_with_stats(self, generation: int = 2) -> Dict[str, Any]
```

Run `gc.collect(generation)` and return collection statistics.

**Parameters**:
- `generation` (`int`): GC generation (`0`, `1`, or `2`). Default: `2`.

**Returns**:
- `Dict[str, Any]`: Dictionary containing `collected`, `uncollectable`, `duration_ms`, `generation`, `before_counts`, and `after_counts`.

**Raises**:
- `ValueError`: If `generation` is not `0`, `1`, or `2`.

**Source**: `core/memory/gc_manager.py:103-145`

#### force_full_collection and get_gc_stats

- `force_full_collection(self) -> None`: Runs `collect_with_stats(generation)` sequentially for generations `0`, `1`, and `2`.
- `get_gc_stats(self) -> Dict[str, Any]`: Returns `enabled`, `thresholds`, `counts`, `collections`, `configured`, and `aggressiveness`.

**Source**: `core/memory/gc_manager.py:147-211`

## Memory Management Workflow

```python
import numpy as np
from core.memory import (
    GarbageCollectionManager,
    MemoryConfig,
    MemoryMonitor,
    SessionManager,
)

config = MemoryConfig.from_env()
config.validate()

monitor = MemoryMonitor(config=config)
session_mgr = SessionManager(config=config)
gc_mgr = GarbageCollectionManager(aggressiveness=config.gc_aggressiveness)
gc_mgr.configure_gc()

session_id = "session_1"
sample_img = np.zeros((224, 224, 3), dtype=np.uint8)

if monitor.check_memory_available(required_mb=1500):
    session_mgr.store_result(session_id, "image", sample_img)
    stats = gc_mgr.collect_with_stats(generation=2)
    print(f"Collected {stats['collected']} objects in {stats['duration_ms']:.2f}ms")

cleaned = session_mgr.cleanup_inactive_sessions()
print(f"Cleaned {cleaned} inactive sessions")
```

## Defaults Reference

Values defined on `core.defaults.MemoryManagementDefaults` (`core/defaults.py:17-132`):

```python
# Model Management
model_cache_size = 2
enable_lazy_loading = True
enable_lru_cache = True

# Image Processing
mmap_threshold_pixels = 2000 * 2000
tile_size = (512, 512)
tile_overlap = 64
enable_inplace_operations = True

# Session Management
session_timeout_minutes = 30
max_session_memory_gb = 10.0
enable_session_compression = False
session_cleanup_interval_minutes = 5

# Memory Monitoring
memory_warning_threshold = 90.0
monitoring_interval_sec = 1.0
enable_memory_profiling = False
enable_background_monitoring = False

# Garbage Collection
gc_aggressiveness = "moderate"
enable_auto_gc = True
gc_threshold_gen0 = 700
gc_threshold_gen1 = 10
gc_threshold_gen2 = 10

# TensorFlow Session
enable_session_cleanup = True
enable_gpu_memory_release = True

# Error Handling
emergency_cleanup_threshold_mb = 500.0
enable_proactive_gc = True
proactive_gc_threshold = 90.0
enable_request_rejection = True

# Performance and Logging
max_peak_memory_gb = 1.5
batch_size = 32
num_workers = 1
enable_structured_logging = True
log_level = "INFO"
enable_metrics_endpoint = False
```

## See Also

- [core.inference](inference.md): Inference engine with session cleanup
- `core/exceptions.py`: `MemoryManagementError`, `InsufficientMemoryError`, `EmergencyCleanupError`, `SessionExpiredError`, `ConfigurationError`
- `core/defaults.py`: `MemoryManagementDefaults` and configuration merge/validation helpers
- Source files: `core/memory/__init__.py`, `core/memory/monitor.py`, `core/memory/config.py`, `core/memory/session_manager.py`, `core/memory/gc_manager.py`
