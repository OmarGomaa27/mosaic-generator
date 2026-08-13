"""
Mosaic Generator — modular, extensible tools for constructing photo mosaics.

The `mosaic_generator` package provides a complete pipeline for building
photo mosaics using a collection of tile images. It supports multiple
reconstruction methods (loop-based and vectorized), preprocessing utilities,
and comprehensive similarity metrics.

This module exposes the public API for the package, allowing users to
import the primary classes and utility functions directly from
`mosaic_generator`.

Main Components
---------------
- TileManager:
      Loads tiles once, resizes them, and computes cached features.
- MosaicBuilder:
      Performs full-pipeline mosaic construction using different methods.
- Image processing utilities:
      Quantization, resizing, grid alignment, overlays, segmentation.
- Metrics:
      MSE, SSIM, PSNR, and formatted metric summaries.

Example
-------
    from mosaic_generator import TileManager, MosaicBuilder
    import numpy as np

    # Initialize tile manager
    tile_manager = TileManager("tiles/")
    print(f"Loaded {len(tile_manager)} tiles")

    # Create builder
    builder = MosaicBuilder(tile_manager, grid_size=16, method="Vectorized")

    # Sample input image (replace with actual image in real usage)
    image = np.zeros((256, 256, 3), dtype=np.uint8)

    # Generate mosaic
    mosaic, stats = builder.create_mosaic(image)

    print(f"Time: {stats['processing_time']:.3f}s")
    print(f"SSIM: {stats['ssim']:.4f}")

Versioning
----------
The package follows semantic versioning (MAJOR.MINOR.PATCH).
"""

__version__ = "2.0.0"
__author__ = "Omar Gomaa"

# Import main classes for direct use
from .tile_manager import TileManager
from .mosaic_builder import MosaicBuilder

# Image processing utilities
from .image_processor import (
    load_image,
    quantize_image,
    resize_image,
    prepare_image_for_grid,
    add_grid_overlay,
    create_segmented_image,
)

# Metrics
from .metrics import (
    compute_mse,
    compute_ssim,
    compute_psnr,
    compute_all_metrics,
    format_metrics,
)

# General utilities
from .utils import (
    avg_color,
    get_grid_aligned_dimensions,
    validate_grid_size,
    validate_image,
)

# Configuration
from . import config

# Public API
__all__ = [
    # Main classes
    "TileManager",
    "MosaicBuilder",

    # Image processing
    "load_image",
    "quantize_image",
    "resize_image",
    "prepare_image_for_grid",
    "add_grid_overlay",
    "create_segmented_image",

    # Metrics
    "compute_mse",
    "compute_ssim",
    "compute_psnr",
    "compute_all_metrics",
    "format_metrics",

    # Utilities
    "avg_color",
    "get_grid_aligned_dimensions",
    "validate_grid_size",
    "validate_image",

    # Configuration
    "config",
]
