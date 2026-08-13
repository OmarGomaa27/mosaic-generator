"""
Image processing functions for the mosaic generator.

This module provides optimized utilities for image loading, resizing,
color quantization, grid extraction, and visualization. The color
quantization uses MiniBatchKMeans for significantly faster performance
compared to standard KMeans, especially on larger images.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from sklearn.cluster import MiniBatchKMeans

from .config import (
    INTERPOLATION_METHOD,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    ENABLE_VALIDATION,
)
from .utils import (
    get_grid_aligned_dimensions,
    validate_image,
    validate_grid_size,
)


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk and convert it to RGB format.

    Parameters:
        image_path (str): Path to the image file.

    Returns:
        np.ndarray: Loaded image in RGB format.

    Raises:
        ValueError: If the image cannot be loaded.
    """
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Failed to load image from {image_path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def quantize_image(img: np.ndarray, n_colors: int) -> np.ndarray:
    """
    Perform color quantization using MiniBatchKMeans.

    This implementation downsamples the image before clustering to reduce
    computation and uses MiniBatchKMeans for significantly faster processing.

    Parameters:
        img (np.ndarray): Input RGB image.
        n_colors (int): Number of colors to quantize to. If 0, quantization is skipped.

    Returns:
        np.ndarray: Quantized image in the original resolution.
    """
    if n_colors <= 0:
        return img

    h, w, c = img.shape

    # Downsample for faster clustering
    max_dim = 256
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_h = int(h * scale)
        new_w = int(w * scale)
        img_small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        img_small = img

    h_small, w_small, _ = img_small.shape
    flat_pixels = img_small.reshape(-1, 3).astype(np.float32)

    # MiniBatchKMeans for efficient quantization
    kmeans = MiniBatchKMeans(
        n_clusters=n_colors,
        batch_size=1000,
        max_iter=100,
        random_state=KMEANS_RANDOM_STATE,
        n_init=3,
    )

    labels = kmeans.fit_predict(flat_pixels)
    palette = kmeans.cluster_centers_.astype(np.uint8)
    quantized_small = palette[labels].reshape(h_small, w_small, 3)

    # Upscale back to original resolution if downsampled
    if (h_small, w_small) != (h, w):
        return cv2.resize(quantized_small, (w, h), interpolation=cv2.INTER_NEAREST)

    return quantized_small


def resize_image(img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize an image to the given width and height.

    Parameters:
        img (np.ndarray): Input image.
        target_size (Tuple[int, int]): Target width and height.

    Returns:
        np.ndarray: Resized image.
    """
    width, height = target_size
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def prepare_image_for_grid(
    img: np.ndarray,
    grid_size: int,
    n_colors: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """
    Prepare an image for mosaic reconstruction.

    Steps:
    1. Resize the image to dimensions divisible by the grid size.
    2. Perform optional color quantization (after resizing to reduce workload).

    Parameters:
        img (np.ndarray): Input RGB image.
        grid_size (int): Grid size for mosaic tiles.
        n_colors (int): Colors for quantization (0 disables quantization).

    Returns:
        Tuple containing:
            processed_img (np.ndarray)
            resized_original (np.ndarray)
            original_dimensions (Tuple[int, int])
            new_dimensions (Tuple[int, int])
    """
    orig_h, orig_w = img.shape[:2]
    original_dims = (orig_h, orig_w)

    # Align dimensions to grid
    new_h = max(grid_size, (orig_h // grid_size) * grid_size)
    new_w = max(grid_size, (orig_w // grid_size) * grid_size)
    new_dims = (new_h, new_w)

    # Resize before quantization (faster)
    if (new_h, new_w) != (orig_h, orig_w):
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = img.copy()

    resized_original = resized.copy()

    # Quantize if needed
    if n_colors > 0:
        processed = quantize_image(resized, n_colors)
    else:
        processed = resized

    return processed, resized_original, original_dims, new_dims


def extract_grid_cells_vectorized(img: np.ndarray, grid_size: int) -> np.ndarray:
    """
    Extract grid cells using vectorized operations.

    Replaces slow nested loops with a reshape-based extraction method.

    Parameters:
        img (np.ndarray): Input image.
        grid_size (int): Size of each grid cell.

    Returns:
        np.ndarray: Array of grid blocks with shape
                    (num_blocks, grid_size, grid_size, 3)
    """
    h, w, _ = img.shape
    n_blocks_h = h // grid_size
    n_blocks_w = w // grid_size

    img = img[:n_blocks_h * grid_size, :n_blocks_w * grid_size]

    blocks = (
        img.reshape(n_blocks_h, grid_size, n_blocks_w, grid_size, 3)
        .swapaxes(1, 2)
        .reshape(-1, grid_size, grid_size, 3)
    )

    return blocks


def add_grid_overlay(
    img: np.ndarray,
    grid_size: int,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Draw a grid overlay on an image.

    Parameters:
        img (np.ndarray): Input image.
        grid_size (int): Grid cell size.
        color (Tuple[int, int, int]): RGB color for grid lines.

    Returns:
        np.ndarray: Image with grid overlay applied.
    """
    output = img.copy()
    h, w = output.shape[:2]

    for y in range(0, h, grid_size):
        cv2.line(output, (0, y), (w, y), color, 1)

    for x in range(0, w, grid_size):
        cv2.line(output, (x, 0), (x, h), color, 1)

    return output


def create_segmented_image(img: np.ndarray, grid_size: int) -> np.ndarray:
    """
    Create a segmented image where each grid cell is replaced
    by its average color.

    Parameters:
        img (np.ndarray): Input image.
        grid_size (int): Grid cell size.

    Returns:
        np.ndarray: Segmented image.
    """
    h, w = img.shape[:2]
    segmented = np.zeros_like(img)

    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = img[y:y + grid_size, x:x + grid_size]
            avg = block.mean(axis=(0, 1)).astype(np.uint8)
            segmented[y:y + grid_size, x:x + grid_size] = avg

    return segmented
