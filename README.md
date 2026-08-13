---
title: Photo Mosaic Generator
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.24.0
app_file: app.py
pinned: false
license: mit
---

# Photo Mosaic Generator

A high-performance photo mosaic generator featuring full-pipeline vectorization, tile caching, and modular image processing.
This project expands on Lab 1 by introducing a complete application structure and achieving 20–100× faster runtime.

---

## Features

* Two reconstruction methods

  * Loop Method (baseline)
  * Vectorized Method (high performance, uses NumPy reshaping and broadcasting)
* Optional color quantization using MiniBatchKMeans
* Real-time similarity metrics: MSE, SSIM, PSNR
* Grid overlay and segmentation visualization
* Performance charts comparing Loop vs Vectorized methods
* Tile caching for major speed improvements
* Full pipeline timing (preprocessing through reconstruction)

---

# Installation

### 1. Clone the repository

```bash
git clone https://huggingface.co/spaces/omargomaa27/mosaic-generator
cd photo-mosaic-generator
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install numpy opencv-python scikit-image scikit-learn gradio matplotlib
```

### 3. Prepare the tiles directory

Place all tile images inside:

```
tiles/
```

Supported formats include: `.jpg`, `.jpeg`, `.png`, `.bmp`

---

# Running the Application

### Local execution

```bash
python app.py
```

### Online deployment (Gradio Space)

Live demo link (replace after deployment):

```
https://huggingface.co/spaces/omargomaa27/mosaic-generator
```

---

# Usage Example (Programmatic)

```python
from mosaic.tile_manager import TileManager
from mosaic.mosaic_builder import MosaicBuilder
import cv2

tiles = TileManager("tiles/")
builder = MosaicBuilder(tiles, grid_size=16, method="Vectorized")

img = cv2.imread("input.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mosaic, stats = builder.create_mosaic(img, n_colors=0)
print(stats["processing_time"])
```

---

# Performance Benchmarks

The following results compare the **Original Loop implementation** and the **Vectorized implementation** using the same 512×512 image (`orange_cat`) across multiple grid sizes.


| Grid Size | Original Time (s) | Vectorized Time (s) | Speedup (×) |
| --------- | ----------------- | ------------------- | ----------- |
| 8         | 0.174516          | 0.133013            | 1.31×       |
| 16        | 0.126509          | 0.001998            | 63.33×      |
| 32        | 0.101521          | 0.003998            | 25.39×      |
| 64        | 0.109509          | 0.016001            | 6.84×       |

### Improvements responsible for performance gains

* Fully vectorized grid extraction
* Broadcasting-based tile matching
* MiniBatchKMeans quantization (10–20× faster than standard KMeans)
* Optimized resizing operations
* Tile resize caching
* Streamlined preprocessing pipeline

---

# Project Structure

```
mosaic/
 ├── config.py
 ├── image_processor.py
 ├── similarity.py
 ├── mosaic_builder.py
 ├── tile_manager.py
 ├── utils.py
app.py
README.md
tiles/
```

---

# Deployment Information

The project is configured for Hugging Face Spaces using the following metadata:

```
---
title: Photo Mosaic Generator
sdk: gradio
app_file: app.py
license: mit
---
```