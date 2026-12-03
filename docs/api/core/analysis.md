# core.analysis - Image Processing

The `core.analysis` package provides image validation, preprocessing, segmentation postprocessing, morphometric feature extraction, and uncertainty calculation for histopathology images.

## Exports

`core/analysis/__init__.py` exports two classes in `__all__`:

- `ImageValidator`: Static image validation and RGB conversion (`core/analysis/preprocessing.py`)
- `ImageProcessor`: Unified class inheriting preprocessing methods from `core.analysis.preprocessing.ImageProcessor` and postprocessing methods from `core.analysis.postprocessing.ImageProcessor`

## Image Validation

### ImageValidator

**Class**: `core.analysis.preprocessing.ImageValidator` (re-exported as `core.analysis.ImageValidator`)

Validates uploaded image bytes against size, format, and pixel count limits.

#### validate_image

```python
@staticmethod
def validate_image(file_bytes: bytes) -> Image.Image
```

Validate image bytes and return a clean RGB PIL image with metadata stripped via `img.convert("RGB")`.

**Parameters**:
- `file_bytes` (`bytes`): Raw bytes of the uploaded image file.

**Returns**:
- `Image.Image`: Validated image in RGB mode.

**Raises**:
- `core.exceptions.ImageValidationError`: Raised if any check fails:
  - File size exceeds `Config.MAX_FILE_SIZE` (50 MB)
  - `img.verify()` raises `ValueError`
  - Image format is not in `Config.ALLOWED_FORMATS` (`{"PNG", "JPEG", "TIFF"}`)
  - Pixel count (`img.width * img.height`) exceeds `Config.MAX_PIXELS` (100,000,000 pixels)

**Example**:
```python
from core.analysis import ImageValidator
from core.exceptions import ImageValidationError

with open("sample.png", "rb") as f:
    file_bytes = f.read()

try:
    img = ImageValidator.validate_image(file_bytes)
    print(f"Valid image: {img.size}")
except ImageValidationError as e:
    print(f"Validation failed: {e}")
```

**Source**: `core/analysis/preprocessing.py:51-109`

## Image Preprocessing and Postprocessing

### ImageProcessor

**Class**: `core.analysis.ImageProcessor`

Combines `core.analysis.preprocessing.ImageProcessor` and `core.analysis.postprocessing.ImageProcessor`.

**Class Attributes**:
- `MAX_DIMENSION`: `Config.SMART_RESIZE_MAX_DIM` (`2048`)

#### smart_resize

```python
@staticmethod
def smart_resize(
    img: np.ndarray,
    max_dim: Optional[int] = None,
) -> Tuple[np.ndarray, float]
```

Downsample an image with `cv2.INTER_AREA` while preserving aspect ratio when either dimension exceeds `max_dim`. Returns `(img, 1.0)` unchanged if both height and width are at or below `max_dim`.

**Parameters**:
- `img` (`np.ndarray`): Input image array with shape `(H, W, C)` or `(H, W)`.
- `max_dim` (`Optional[int]`): Maximum allowed dimension in pixels. Defaults to `ImageProcessor.MAX_DIMENSION` (`2048`).

**Returns**:
- `Tuple[np.ndarray, float]`: `(resized, scale)` where `scale` is `1.0` if no resizing occurred, or `max_dim / max(h, w)`.

**Example**:
```python
import numpy as np
from core.analysis import ImageProcessor

img = np.random.randint(0, 255, size=(4000, 3000, 3), dtype=np.uint8)
resized, scale = ImageProcessor.smart_resize(img, max_dim=2048)
print(f"Original: {img.shape}, Resized: {resized.shape}, Scale: {scale:.3f}")
```

**Source**: `core/analysis/preprocessing.py:119-147`

#### load_image_mmap

```python
@staticmethod
def load_image_mmap(
    path: str,
    memory_config: Optional[MemoryConfig] = None,
) -> np.ndarray
```

Load an image from disk. If `width * height` exceeds `memory_config.mmap_threshold_pixels` (default `4_000_000`), writes the array to a temporary `.npy` file, opens it with `np.load(temp_path, mmap_mode="r")`, and attaches `_temp_path` for later removal via `cleanup_mmap()`.

**Parameters**:
- `path` (`str`): Path to the image file.
- `memory_config` (`Optional[MemoryConfig]`): Configuration object. Uses `MemoryConfig()` if `None`.

**Returns**:
- `np.ndarray`: In-memory NumPy array for smaller images, or a read-only memory-mapped array for images above the threshold.

**Raises**:
- `FileNotFoundError`: If `path` does not exist.
- `ValueError`: If decoding raises `ValueError`.

**Source**: `core/analysis/preprocessing.py:149-206`

#### generate_tiles

```python
@staticmethod
def generate_tiles(
    image: np.ndarray,
    tile_size: Tuple[int, int],
    overlap: int = 0,
) -> Generator[Tuple[np.ndarray, Tuple[int, int]], None, None]
```

Yield `(tile, (row, col))` slices across an image without copying the full grid up front. Edge tiles may be smaller than `tile_size` when image dimensions are not exact multiples of the step size.

**Parameters**:
- `image` (`np.ndarray`): Source image array.
- `tile_size` (`Tuple[int, int]`): `(tile_height, tile_width)` in pixels.
- `overlap` (`int`): Overlap between adjacent tiles in pixels. Default: `0`.

**Yields**:
- `Tuple[np.ndarray, Tuple[int, int]]`: Tile view and `(row, col)` top-left origin.

**Raises**:
- `ValueError`: If `overlap >= tile_height` or `overlap >= tile_width`.

**Source**: `core/analysis/preprocessing.py:208-248`

#### normalize_inplace

```python
@staticmethod
def normalize_inplace(
    image: NDArray[np.uint8],
    mean: NDArray[np.float32],
    std: NDArray[np.float32],
) -> NDArray[np.uint8]
```

Subtract `mean` and divide by `std` in place (`image -= mean; image /= std`). Note that NumPy raises a `UFuncTypeError` if `image` has an integer dtype such as `uint8` and `mean` or `std` is floating point; pass a writeable floating-point array when using float statistics.

**Parameters**:
- `image` (`NDArray[np.uint8]`): Writeable image array modified in place.
- `mean` (`NDArray[np.float32]`): Mean values for normalization.
- `std` (`NDArray[np.float32]`): Standard deviation values.

**Returns**:
- `NDArray[np.uint8]`: Reference to the modified `image` array.

**Raises**:
- `ValueError`: If `image.flags.writeable` is `False`.

**Source**: `core/analysis/preprocessing.py:250-275`

#### convert_colorspace_inplace

```python
@staticmethod
def convert_colorspace_inplace(
    image: NDArray[np.uint8],
    conversion: str,
) -> NDArray[np.uint8]
```

Convert an image color space using `cv2.cvtColor` with `getattr(cv2, f"COLOR_{conversion}")`. Copies the result back into `image` when the output shape matches `image.shape`; otherwise returns the newly allocated array.

**Parameters**:
- `image` (`NDArray[np.uint8]`): Writeable input image array.
- `conversion` (`str`): OpenCV color conversion suffix (for example, `"RGB2LAB"`).

**Returns**:
- `NDArray[np.uint8]`: Converted image array.

**Raises**:
- `ValueError`: If `image.flags.writeable` is `False` or `COLOR_{conversion}` is not a valid `cv2` attribute.

**Source**: `core/analysis/preprocessing.py:277-309`

#### resize_inplace

```python
@staticmethod
def resize_inplace(
    image: NDArray[np.uint8],
    target_size: Tuple[int, int],
) -> NDArray[np.uint8]
```

Resize an image via `cv2.resize`. Despite the method name, `cv2.resize` returns a newly allocated array.

**Parameters**:
- `image` (`NDArray[np.uint8]`): Input image array.
- `target_size` (`Tuple[int, int]`): Target `(height, width)` dimensions in pixels.

**Returns**:
- `NDArray[np.uint8]`: Resized image array.

**Source**: `core/analysis/preprocessing.py:311-326`

#### cleanup_mmap

```python
@staticmethod
def cleanup_mmap(image: NDArray) -> None
```

Delete the temporary `.npy` file referenced by `image._temp_path` if present, ignoring cleanup exceptions.

**Parameters**:
- `image` (`NDArray`): Memory-mapped array returned by `load_image_mmap()`.

**Source**: `core/analysis/preprocessing.py:328-345`

#### process_with_cleanup

```python
@staticmethod
def process_with_cleanup(
    operation_func,
    *args,
    gc_manager: Optional[GarbageCollectionManager] = None,
    **kwargs,
)
```

Execute `operation_func(*args, **kwargs)` and run garbage collection in a `finally` block using `gc_manager.collect_with_stats(generation=0)` when `gc_manager` is provided, or `gc.collect()` otherwise.

**Parameters**:
- `operation_func` (`Callable`): Function to invoke.
- `*args`: Positional arguments forwarded to `operation_func`.
- `gc_manager` (`Optional[GarbageCollectionManager]`): Optional GC manager instance.
- `**kwargs`: Keyword arguments forwarded to `operation_func`.

**Returns**:
- Return value of `operation_func(*args, **kwargs)`.

**Source**: `core/analysis/preprocessing.py:347-373`

#### macenko_normalize

```python
@staticmethod
def macenko_normalize(
    img: NDArray[np.uint8],
    Io: int = Config.MACENKO_IO,
    alpha: float = Config.MACENKO_ALPHA,
    beta: float = Config.MACENKO_BETA,
) -> NDArray[np.uint8]
```

Normalize H&E stain appearance using the Macenko method. Downsamples inputs larger than `Config.MACENKO_DOWNSAMPLE_MAX` (`1024`) before SVD/covariance estimation, upscales back to original size if downsampled, and triggers `GarbageCollectionManager().collect_with_stats(generation=0)`.

**Parameters**:
- `img` (`NDArray[np.uint8]`): Input RGB image array.
- `Io` (`int`): Transmitted light intensity. Default: `Config.MACENKO_IO` (`240`).
- `alpha` (`float`): Percentile for stain vector angle bounds. Default: `Config.MACENKO_ALPHA` (`1.0`).
- `beta` (`float`): Optical density threshold. Default: `Config.MACENKO_BETA` (`0.15`).

**Returns**:
- `NDArray[np.uint8]`: Normalized RGB image, or the original `img` if fewer than 10 pixels exceed `beta` or if `np.linalg.LinAlgError`, `ValueError`, or another `Exception` occurs.

**Source**: `core/analysis/preprocessing.py:375-455`

#### adaptive_watershed

```python
@staticmethod
def adaptive_watershed(
    pred_nuc: NDArray[np.float32],
    pred_con: NDArray[np.float32],
) -> NDArray[np.int32]
```

Separate touching nuclei using marker-controlled watershed on nucleus and contour probability maps. Thresholds both maps against `Config.NUC_THRESHOLD` (`0.4`) and `Config.CON_THRESHOLD` (`0.3`), opens markers with `Config.MORPHOLOGY_KERNEL_SIZE` (`(3, 3)`), detects distance-transform peaks using `Config.PEAK_DETECTION_FOOTPRINT` (`(5, 5)`) and `Config.PEAK_MIN_DISTANCE` (`5`), runs `skimage.segmentation.watershed`, and runs generation-0 GC before returning.

**Parameters**:
- `pred_nuc` (`NDArray[np.float32]`): Nucleus probability map with shape `(H, W)`.
- `pred_con` (`NDArray[np.float32]`): Contour probability map with shape `(H, W)`.

**Returns**:
- `NDArray[np.int32]`: Labeled segmentation mask (`0` = background, `1+` = segmented cell instances).

**Example**:
```python
import numpy as np
from core.analysis import ImageProcessor

pred_nuc = np.random.rand(512, 512).astype(np.float32)
pred_con = np.random.rand(512, 512).astype(np.float32)
labels = ImageProcessor.adaptive_watershed(pred_nuc, pred_con)
print(f"Detected {labels.max()} cells")
```

**Source**: `core/analysis/postprocessing.py:30-72`

#### calculate_morphometrics

```python
@staticmethod
def calculate_morphometrics(label_mask: NDArray[np.int32]) -> pd.DataFrame
```

Extract per-cell morphometric features from `skimage.measure.regionprops(label_mask)`. Regions with `area < Config.MIN_CELL_AREA_PIXELS` (`30`) or `perimeter == 0` are excluded.

**Parameters**:
- `label_mask` (`NDArray[np.int32]`): Labeled segmentation mask with shape `(H, W)`.

**Returns**:
- `pd.DataFrame`: DataFrame with one row per retained region and columns:
  - `Area`: Region area in pixels
  - `Perimeter`: Integer-truncated perimeter (`int(prop.perimeter)`)
  - `Circularity`: `(4 * pi * area) / (perimeter ** 2)` rounded to 3 decimals
  - `Solidity`: `prop.solidity` rounded to 3 decimals
  - `Aspect_Ratio`: `prop.axis_major_length / (prop.axis_minor_length + 1e-5)` rounded to 2 decimals

If no regions satisfy the area and perimeter filters, returns an empty `pd.DataFrame` with no columns.

**Example**:
```python
from core.analysis import ImageProcessor

df = ImageProcessor.calculate_morphometrics(labels)
if not df.empty:
    print(f"Mean area: {df['Area'].mean():.1f} pixels")
    print(f"Mean circularity: {df['Circularity'].mean():.3f}")
```

**Source**: `core/analysis/postprocessing.py:74-108`

#### calculate_entropy

```python
@staticmethod
def calculate_entropy(prob_map: NDArray[np.float32]) -> NDArray[np.float32]
```

Compute pixel-wise binary Shannon entropy (in nats, natural logarithm) after clipping probabilities to `[Config.PROB_CLIP_MIN, Config.PROB_CLIP_MAX]` (`[1e-7, 1.0 - 1e-7]`).

**Parameters**:
- `prob_map` (`NDArray[np.float32]`): Probability map with shape `(H, W)` and values in `[0.0, 1.0]`.

**Returns**:
- `NDArray[np.float32]`: Entropy map with the same shape, bounded by `[0, ln(2)]` (approximately `[0.0, 0.693]`).

**Example**:
```python
import numpy as np
from core.analysis import ImageProcessor

prob_map = np.random.rand(512, 512).astype(np.float32)
entropy = ImageProcessor.calculate_entropy(prob_map)
print(f"Mean uncertainty: {entropy.mean():.3f}")
```

**Source**: `core/analysis/postprocessing.py:110-123`

## End-to-End Pipelines

### Preprocessing Pipeline

```python
import cv2
import numpy as np
from core.analysis import ImageProcessor, ImageValidator

with open("sample.png", "rb") as f:
    file_bytes = f.read()

img = ImageValidator.validate_image(file_bytes)
img_array = np.array(img)

resized, scale = ImageProcessor.smart_resize(img_array, max_dim=2048)
normalized = ImageProcessor.macenko_normalize(resized)

final = cv2.resize(normalized, (224, 224))
print(f"Preprocessed image shape: {final.shape}, dtype: {final.dtype}")
```

### Postprocessing Pipeline

```python
from core.analysis import ImageProcessor

labels = ImageProcessor.adaptive_watershed(nuc_prob, con_prob)
df = ImageProcessor.calculate_morphometrics(labels)
entropy = ImageProcessor.calculate_entropy(nuc_prob)

print(f"Total cells: {labels.max()}")
if not df.empty:
    print(f"Mean area: {df['Area'].mean():.1f} pixels")
    print(f"Mean circularity: {df['Circularity'].mean():.3f}")
print(f"Mean uncertainty: {entropy.mean():.3f}")
```

## Configuration

Image processing constants read from `config.settings.Config`:

```python
NUC_THRESHOLD = 0.4
CON_THRESHOLD = 0.3
MIN_CELL_AREA_PIXELS = 30
MORPHOLOGY_KERNEL_SIZE = (3, 3)
PEAK_DETECTION_FOOTPRINT = (5, 5)
PEAK_MIN_DISTANCE = 5
MACENKO_IO = 240
MACENKO_ALPHA = 1.0
MACENKO_BETA = 0.15
SMART_RESIZE_MAX_DIM = 2048
MACENKO_DOWNSAMPLE_MAX = 1024
PROB_CLIP_MIN = 1e-7
PROB_CLIP_MAX = 1.0 - 1e-7
```

## See Also

- [core.inference](inference.md): Classification and segmentation inference
- [core.memory](memory.md): `MemoryConfig` and `GarbageCollectionManager`
- `config/settings.py`: `Config` constants
- Source files: `core/analysis/__init__.py`, `core/analysis/preprocessing.py`, `core/analysis/postprocessing.py`
