"""
Utility functions for the mosaic generator.

This module provides helper functions used across different components.
"""

import numpy as np
from typing import Tuple


def avg_color(img: np.ndarray) -> np.ndarray:
    """
    Calculate the average color of an image.
    
    Parameters:
        img (np.ndarray): Input image array of shape (H, W, 3)
    
    Returns:
        np.ndarray: Average color as array of shape (3,)
    """
    return img.mean(axis=(0, 1))


def get_grid_aligned_dimensions(h: int, w: int, grid_size: int) -> Tuple[int, int]:
    """
    Calculate dimensions divisible by grid_size while preserving aspect ratio.
    
    Parameters:
        h (int): Original height
        w (int): Original width
        grid_size (int): Size of grid cells
    
    Returns:
        Tuple[int, int]: New (height, width) both divisible by grid_size
    """
    # Simple truncation - fastest method
    new_h = (h // grid_size) * grid_size
    new_w = (w // grid_size) * grid_size
    
    # Ensure at least one grid cell
    if new_h < grid_size:
        new_h = grid_size
    if new_w < grid_size:
        new_w = grid_size
    
    return new_h, new_w


def validate_grid_size(grid_size: int, min_size: int = 8, max_size: int = 64) -> None:
    """
    Validate that grid size is within acceptable range.
    
    Parameters:
        grid_size (int): Grid size to validate
        min_size (int): Minimum allowed grid size (default: 8)
        max_size (int): Maximum allowed grid size (default: 64)
    
    Raises:
        ValueError: If grid_size is outside the acceptable range
    """
    if not isinstance(grid_size, int):
        raise ValueError(f"Grid size must be an integer, got {type(grid_size)}")
    
    if grid_size < min_size or grid_size > max_size:
        raise ValueError(
            f"Grid size must be between {min_size} and {max_size}, got {grid_size}"
        )


def validate_image(img: np.ndarray) -> None:
    """
    Validate that the input is a valid image array.
    
    Parameters:
        img (np.ndarray): Image array to validate
    
    Raises:
        ValueError: If image is not valid
    """
    if img is None:
        raise ValueError("Image cannot be None")
    
    if not isinstance(img, np.ndarray):
        raise ValueError(f"Image must be a numpy array, got {type(img)}")
    
    if img.ndim != 3:
        raise ValueError(f"Image must have 3 dimensions (H, W, C), got {img.ndim}")
    
    if img.shape[2] != 3:
        raise ValueError(f"Image must have 3 channels (RGB), got {img.shape[2]}")
    
    if img.size == 0:
        raise ValueError("Image cannot be empty")