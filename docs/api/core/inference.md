# core.inference - Model Inference

The `core.inference` package provides `InferenceEngine` for TensorFlow/Keras session management alongside classification, segmentation, and CAM visualization functions.

## Table of Contents

- [InferenceEngine](#inferenceengine)
- [Classification Functions](#classification-functions)
- [Segmentation Functions](#segmentation-functions)
- [CAM Visualization](#cam-visualization)
- [Model Loading and Memory Cleanup](#model-loading-and-memory-cleanup)

## InferenceEngine

**Class**: `core.inference.engine.InferenceEngine` (re-exported as `core.inference.InferenceEngine`)

Manages TensorFlow inference contexts and post-inference cleanup through `ModelManager`, `MemoryMonitor`, and `GarbageCollectionManager`.

### Constructor

```python
def __init__(
    self,
    model_manager: Optional[ModelManager] = None,
    memory_monitor: Optional[MemoryMonitor] = None,
    gc_manager: Optional[GarbageCollectionManager] = None,
)
```

**Parameters**:
- `model_manager` (`Optional[ModelManager]`): Model manager instance. If `None`, calls `ModelManager.get_instance()`.
- `memory_monitor` (`Optional[MemoryMonitor]`): Optional memory monitor used by `predict_with_cleanup()` to profile predictions.
- `gc_manager` (`Optional[GarbageCollectionManager]`): Optional GC manager used during TensorFlow session cleanup. If `None`, creates `GarbageCollectionManager()`.

**Example**:
```python
from core.inference import InferenceEngine
from core.memory import MemoryConfig, MemoryMonitor
from core.models import ModelManager

config = MemoryConfig.from_env()
config.model_paths = {
    "classifier": "./models/efficientnetv2s_classification.keras",
    "segmenter": "./models/cianet_segmentation.keras",
}
monitor = MemoryMonitor(config=config)
manager = ModelManager.get_instance(config=config, memory_monitor=monitor)

engine = InferenceEngine(model_manager=manager, memory_monitor=monitor)
```

**Source**: `core/inference/engine.py:134-158`

### Methods

#### predict_with_cleanup

```python
def predict_with_cleanup(
    self,
    model_name: str,
    input_data: np.ndarray,
    batch_size: int = 32,
) -> np.ndarray
```

Load a model by name through `ModelManager`, run `model.predict(input_data, batch_size=batch_size, verbose=0)`, and run `_cleanup_tensorflow_session()` in a `finally` block. If `memory_monitor` was supplied to `InferenceEngine`, wraps inference in `memory_monitor.profile_memory(f"predict_{model_name}")`.

**Parameters**:
- `model_name` (`str`): Registered model key in `ModelManager` (such as `"classifier"` or `"segmenter"`).
- `input_data` (`np.ndarray`): Model input batch array.
- `batch_size` (`int`): Batch size passed to `model.predict()`. Default: `32`.

**Returns**:
- `np.ndarray`: Raw prediction output from `model.predict()`.

**Raises**:
- `RuntimeError`: Wraps any exception raised while loading the model or running prediction.

**Example**:
```python
import numpy as np
from core.inference import InferenceEngine

engine = InferenceEngine()
batch = np.zeros((1, 224, 224, 3), dtype=np.float32)
predictions = engine.predict_with_cleanup("classifier", batch, batch_size=1)
```

**Source**: `core/inference/engine.py:229-324`

#### predict_tiles

```python
def predict_tiles(
    self,
    model_name: str,
    tile_generator: Generator[tuple, None, None],
    batch_size: int = 32,
) -> Generator[np.ndarray, None, None]
```

Yield predictions one tile at a time from a `(tile, position)` generator (such as `ImageProcessor.generate_tiles()`). Expands 3D `(H, W, C)` tiles with a leading batch dimension, triggers `gc.collect()` every 10 tiles, and cleans up the TensorFlow session in `finally`.

**Parameters**:
- `model_name` (`str`): Registered model key in `ModelManager`.
- `tile_generator` (`Generator[tuple, None, None]`): Generator yielding `(tile, position)` tuples.
- `batch_size` (`int`): Batch size passed to `model.predict()`. Default: `32`.

**Yields**:
- `np.ndarray`: Model prediction for each tile.

**Raises**:
- `RuntimeError`: Wraps any exception encountered during model loading or tile prediction.

**Source**: `core/inference/engine.py:326-403`

#### inference_context

```python
@contextmanager
def inference_context(self, model_name: str) -> Generator[Any, None, None]
```

Context manager that acquires a cached Keras model via `self.model_manager.get_model(model_name)` and runs `_cleanup_tensorflow_session()` on exit even if an exception occurs.

**Parameters**:
- `model_name` (`str`): Registered model key in `ModelManager`.

**Yields**:
- Loaded TensorFlow/Keras model.

**Example**:
```python
with engine.inference_context("classifier") as model:
    preds = model.predict(input_batch, verbose=0)
```

**Source**: `core/inference/engine.py:405-457`

## Classification Functions

### predict_classification

**Function**: `core.inference.classifier.predict_classification`

```python
def predict_classification(
    img: NDArray[np.uint8],
    engine=None,
    legacy_classifier=None,
    predict_structured_fn=None,
    cleanup_fn=None,
) -> Tuple[int, float, NDArray[np.float32]]
```

Resize `img` to `Config.IMG_SIZE` (`(224, 224)`), cast to a `(1, 224, 224, 3)` `float32` tensor without dividing by `255.0`, and classify into one of three classes in `Config.CLASSES` (`0` = Benign, `1` = Adenocarcinoma, `2` = Squamous Cell Carcinoma). Increments the `MODEL_PREDICTIONS` Prometheus counter on completion.

If `engine` is provided, runs inside `engine.inference_context("classifier")`. If `engine` is `None` or raises an exception, falls back to `legacy_classifier`. If `cleanup_fn` is provided, calls it in the legacy path's `finally` block.

**Parameters**:
- `img` (`NDArray[np.uint8]`): Input RGB image with shape `(H, W, 3)`.
- `engine` (`Optional[InferenceEngine]`): `InferenceEngine` instance.
- `legacy_classifier` (`Optional[Any]`): Fallback Keras model when `engine` is `None` or fails.
- `predict_structured_fn` (`Optional[Callable]`): Optional callable `(model, img_tensor) -> preds` replacing `model.predict(img_tensor, verbose=0)`.
- `cleanup_fn` (`Optional[Callable]`): Optional cleanup callback executed in the legacy `finally` block.

**Returns**:
- `Tuple[int, float, NDArray[np.float32]]`:
  - `class_idx`: Predicted class index (`0`, `1`, or `2`, returned via `np.argmax`)
  - `confidence`: Maximum predicted probability (`np.max(preds)`)
  - `img_tensor`: Preprocessed tensor of shape `(1, 224, 224, 3)` and dtype `float32`

**Raises**:
- `core.exceptions.InferenceError`: If `engine` is unavailable or fails and `legacy_classifier` is `None`, or if legacy prediction fails.

**Example**:
```python
import numpy as np
from PIL import Image
from config import Config
from core.inference import InferenceEngine
from core.inference.classifier import predict_classification

engine = InferenceEngine()
img = np.array(Image.open("tissue_slide.png").convert("RGB"))
class_idx, confidence, img_tensor = predict_classification(img, engine=engine)

print(f"Predicted: {Config.CLASSES[class_idx]}")
print(f"Confidence: {confidence:.2%}")
```

**Source**: `core/inference/classifier.py:50-223`

## Segmentation Functions

### predict_segmentation

**Function**: `core.inference.segmenter.predict_segmentation`

```python
def predict_segmentation(
    img: NDArray[np.uint8],
    engine=None,
    legacy_segmenter=None,
    predict_structured_fn=None,
    cleanup_fn=None,
) -> Tuple[NDArray[np.float32], NDArray[np.float32], float]
```

Resize `img` to `(224, 224)`, normalize to `[0, 1]` (`astype(np.float32) / 255.0`), run the `"segmenter"` model via `engine.inference_context("segmenter")` (or `legacy_segmenter` fallback), and resize the nucleus and contour probability maps back to the original `(H, W)` resolution.

**Parameters**:
- `img` (`NDArray[np.uint8]`): Input RGB image with shape `(H, W, 3)`.
- `engine` (`Optional[InferenceEngine]`): `InferenceEngine` instance.
- `legacy_segmenter` (`Optional[Any]`): Fallback Keras model when `engine` is `None` or fails.
- `predict_structured_fn` (`Optional[Callable]`): Optional callable `(model, img_tensor) -> preds`.
- `cleanup_fn` (`Optional[Callable]`): Optional cleanup callback executed in the legacy `finally` block.

**Returns**:
- `Tuple[NDArray[np.float32], NDArray[np.float32], float]`:
  - `nuc_final`: Nucleus probability map resized to `(H, W)`
  - `con_final`: Contour probability map resized to `(H, W)`
  - `seg_confidence`: Mean of `nuc_prob[nuc_prob > 0.5]`, or `0.0` if no pixels exceed `0.5`

**Raises**:
- `core.exceptions.InferenceError`: If `engine` is unavailable or fails and `legacy_segmenter` is `None`, or if legacy prediction fails.

**Example**:
```python
import numpy as np
from PIL import Image
from core.analysis import ImageProcessor
from core.inference import InferenceEngine
from core.inference.segmenter import predict_segmentation

engine = InferenceEngine()
img = np.array(Image.open("tissue_slide.png").convert("RGB"))
nuc_prob, con_prob, seg_conf = predict_segmentation(img, engine=engine)

mask = ImageProcessor.adaptive_watershed(nuc_prob, con_prob)
print(f"Segmentation confidence: {seg_conf:.2%}, detected cells: {mask.max()}")
```

**Source**: `core/inference/segmenter.py:47-220`

## CAM Visualization

### generate_gradcam

**Function**: `core.inference.classifier.generate_gradcam`

```python
def generate_gradcam(
    img_tensor: NDArray[np.float32],
    class_idx: int,
    classifier_model,
    call_structured_fn=None,
) -> NDArray[np.float32]
```

Generate a Class Activation Map (CAM) heatmap from the classifier model. Locates the backbone layer (matching `"efficientnet"` or `"resnet"` in `layer.name`, or the model itself), extracts feature maps from the target convolutional layer (matching `top_activation`, `top_conv`, `conv5_block3_out`, `post_swish`, or the last 4D output layer with spatial dimension > 1), weights them by the last `Dense` layer weights for `class_idx`, applies ReLU, and normalizes to `[0, 1]`.

If the target convolutional layer or dense layer cannot be extracted, or if computation raises an exception, falls back to `_activation_based_cam()`. If `classifier_model` is `None`, TensorFlow cannot be imported, or `_activation_based_cam()` fails, returns a zero array of shape `(224, 224)`.

**Parameters**:
- `img_tensor` (`NDArray[np.float32]`): Preprocessed tensor of shape `(1, 224, 224, 3)` returned by `predict_classification()`.
- `class_idx` (`int`): Target class index (`0`, `1`, or `2`).
- `classifier_model` (`Any`): Loaded Keras classifier model.
- `call_structured_fn` (`Optional[Callable]`): Optional callable `(feature_model, input_tensor, training=False)` for model invocation.

**Returns**:
- `NDArray[np.float32]`: Normalized heatmap in `[0.0, 1.0]` (typically `(7, 7)` for EfficientNetV2-S, or `(224, 224)` zero array on early fallback/error).

**Example**:
```python
import cv2
from core.inference.classifier import generate_gradcam, predict_classification

class_idx, confidence, img_tensor = predict_classification(img, engine=engine)
with engine.model_manager.get_model("classifier") as model:
    heatmap = generate_gradcam(img_tensor, class_idx, model)

heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
```

**Source**: `core/inference/classifier.py:226-489`

## Model Loading and Memory Cleanup

### Model Loading

`InferenceEngine` delegates model loading and caching to `ModelManager` (`core/models/manager.py`):

- Models are loaded lazily with `tf.keras.models.load_model(model_path, compile=False)` on first request and stored in an LRU cache (`MemoryConfig.model_cache_size`, default `2`).
- Model paths are resolved from `MemoryConfig.model_paths` or `ModelManager.set_model_path()`.
- On initialization, `ModelManager` enables XLA JIT (`tf.config.optimizer.set_jit(True)`) and sets `mixed_float16` global policy when a GPU is detected. After loading a model from disk, it runs a warm-up pass with a `(1, 224, 224, 3)` zero tensor.
- Expected SHA256 hashes are declared in `Config.MODEL_CHECKSUMS` (`config/settings.py:319-322`), though `ModelManager._load_model()` does not perform checksum verification automatically.

### TensorFlow Session Cleanup

After `predict_with_cleanup()`, `predict_tiles()`, or `inference_context()` exits, `InferenceEngine._cleanup_tensorflow_session()` runs:

1. `tf.keras.backend.clear_session()`
2. `tf.compat.v1.reset_default_graph()` (if available)
3. `tf.config.experimental.reset_memory_stats(device.name)` for detected GPU devices
4. `gc_manager.collect_with_stats(generation=2)` (or `gc.collect()` if no `gc_manager` is set)

## See Also

- [core.analysis](analysis.md): Preprocessing and postprocessing via `ImageValidator` and `ImageProcessor`
- [core.memory](memory.md): `MemoryConfig`, `MemoryMonitor`, and `GarbageCollectionManager`
- Source files: `core/inference/__init__.py`, `core/inference/engine.py`, `core/inference/classifier.py`, `core/inference/segmenter.py`
