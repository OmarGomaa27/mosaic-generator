"""
Configuration constants for the mosaic generator.

This module contains all configuration parameters used throughout the application.
"""

import os

# Directory paths
if os.environ.get("SPACE_ID"):  # Running on Hugging Face Spaces
    PROJECT_ROOT = "/home/user/app"
else:  # Running locally
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TILE_FOLDER = os.path.join(PROJECT_ROOT, "tiles")
TILE_FOLDER = os.environ.get("TILE_FOLDER", TILE_FOLDER)

# Default parameters
DEFAULT_GRID_SIZE = 16
DEFAULT_TILE_SIZE = 32
MIN_GRID_SIZE = 8
MAX_GRID_SIZE = 64
GRID_SIZE_STEP = 8

# Image processing
DEFAULT_N_COLORS = 0  # 0 means no quantization
MIN_N_COLORS = 0
MAX_N_COLORS = 32
INTERPOLATION_METHOD = "AREA"  # AREA is faster than LANCZOS4

# Supported image formats
SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp")

# Performance optimization flags
ENABLE_CACHING = True
ENABLE_VALIDATION = False  # Disable for production speed (set True for debugging)
KMEANS_N_INIT = 5
KMEANS_RANDOM_STATE = 42


# Visualization
GRID_LINE_COLOR = (0, 255, 0)  # Green in RGB
GRID_LINE_THICKNESS = 1
CHART_FIGSIZE = (8, 6)
CHART_DPI = 100