"""
Similarity metrics for evaluating mosaic quality.

This module provides functions to compute various similarity metrics
between original and reconstructed images.
"""

import cv2
import numpy as np
from typing import Tuple, Dict
from skimage.metrics import structural_similarity as ssim

from .utils import validate_image


def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute Mean Squared Error between two images.
    
    MSE measures the average squared difference between pixel values.
    Lower values indicate higher similarity (0 = identical).
    
    Parameters:
        img1 (np.ndarray): First image
        img2 (np.ndarray): Second image (must have same shape as img1)
    
    Returns:
        float: MSE value
    
    Raises:
        ValueError: If images have different shapes
    
    Example:
        >>> img1 = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> img2 = np.ones((100, 100, 3), dtype=np.uint8) * 10
        >>> mse = compute_mse(img1, img2)
        >>> print(f"MSE: {mse:.2f}")
        MSE: 100.00
    """
    validate_image(img1)
    validate_image(img2)
    
    if img1.shape != img2.shape:
        raise ValueError(
            f"Images must have same shape. Got {img1.shape} and {img2.shape}"
        )
    
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    return float(mse)


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute Structural Similarity Index (SSIM) between two images.
    
    SSIM measures perceived quality considering luminance, contrast, and structure.
    Values range from -1 to 1, where 1 indicates perfect similarity.
    
    Parameters:
        img1 (np.ndarray): First image (RGB)
        img2 (np.ndarray): Second image (RGB, must have same shape as img1)
    
    Returns:
        float: SSIM value between -1 and 1
    
    Raises:
        ValueError: If images have different shapes
    
    Example:
        >>> img1 = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> img2 = img1 + 5  # Slightly different
        >>> ssim_val = compute_ssim(img1, img2)
        >>> print(f"SSIM: {ssim_val:.4f}")
        SSIM: 0.9850
    """
    validate_image(img1)
    validate_image(img2)
    
    if img1.shape != img2.shape:
        raise ValueError(
            f"Images must have same shape. Got {img1.shape} and {img2.shape}"
        )
    
    # Convert to grayscale for SSIM computation
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    
    # Compute SSIM
    ssim_val = ssim(gray1, gray2, data_range=255)
    return float(ssim_val)


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) between two images.
    
    PSNR is a common metric for image quality, expressed in decibels (dB).
    Higher values indicate better quality. Typical values:
    - 30-40 dB: Good quality
    - 20-30 dB: Acceptable quality
    - < 20 dB: Poor quality
    
    Parameters:
        img1 (np.ndarray): First image
        img2 (np.ndarray): Second image (must have same shape as img1)
    
    Returns:
        float: PSNR value in dB (infinite if images are identical)
    
    Raises:
        ValueError: If images have different shapes
    
    Example:
        >>> img1 = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> img2 = np.ones((100, 100, 3), dtype=np.uint8) * 10
        >>> psnr = compute_psnr(img1, img2)
        >>> print(f"PSNR: {psnr:.2f} dB")
        PSNR: 28.13 dB
    """
    validate_image(img1)
    validate_image(img2)
    
    if img1.shape != img2.shape:
        raise ValueError(
            f"Images must have same shape. Got {img1.shape} and {img2.shape}"
        )
    
    mse = compute_mse(img1, img2)
    
    # Handle identical images
    if mse == 0:
        return float('inf')
    
    # PSNR formula: 10 * log10(MAX^2 / MSE)
    max_pixel = 255.0
    psnr = 10 * np.log10((max_pixel ** 2) / mse)
    return float(psnr)


def compute_all_metrics(img1: np.ndarray, img2: np.ndarray) -> Dict[str, float]:
    """
    Compute all available similarity metrics between two images.
    
    Parameters:
        img1 (np.ndarray): First image (typically original)
        img2 (np.ndarray): Second image (typically reconstruction)
    
    Returns:
        Dict[str, float]: Dictionary with keys 'mse', 'ssim', 'psnr'
    
    Raises:
        ValueError: If images have different shapes or are invalid
    
    Example:
        >>> original = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mosaic = original + np.random.randint(-5, 5, original.shape)
        >>> metrics = compute_all_metrics(original, mosaic)
        >>> print(metrics)
        {'mse': 12.34, 'ssim': 0.9876, 'psnr': 37.21}
    """
    return {
        'mse': compute_mse(img1, img2),
        'ssim': compute_ssim(img1, img2),
        'psnr': compute_psnr(img1, img2)
    }


def format_metrics(metrics: Dict[str, float]) -> str:
    """
    Format metrics dictionary into a readable string.
    
    Parameters:
        metrics (Dict[str, float]): Dictionary of metric values
    
    Returns:
        str: Formatted string representation
    
    Example:
        >>> metrics = {'mse': 12.34, 'ssim': 0.9876, 'psnr': 37.21}
        >>> print(format_metrics(metrics))
        MSE: 12.34 | SSIM: 0.9876 | PSNR: 37.21 dB
    """
    parts = []
    
    if 'mse' in metrics:
        parts.append(f"MSE: {metrics['mse']:.2f}")
    
    if 'ssim' in metrics:
        parts.append(f"SSIM: {metrics['ssim']:.4f}")
    
    if 'psnr' in metrics:
        psnr_val = metrics['psnr']
        if np.isinf(psnr_val):
            parts.append("PSNR: ∞ dB (identical)")
        else:
            parts.append(f"PSNR: {psnr_val:.2f} dB")
    
    return " | ".join(parts)