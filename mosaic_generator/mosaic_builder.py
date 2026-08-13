"""
Main mosaic construction logic.
"""

import time
from typing import Dict, Tuple, Literal

import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim_func

from .tile_manager import TileManager
from .image_processor import prepare_image_for_grid
from .utils import avg_color


class MosaicBuilder:
    """
    Builds photo mosaics with either a baseline loop method or a vectorized method.

    In this implementation, the reported processing time measures the full pipeline:
    - Image preprocessing and resizing
    - Optional color quantization
    - Tile resizing (with caching in TileManager)
    - Tile matching (loop or vectorized)
    - Similarity metrics and intermediate visualizations
    """

    def __init__(
        self,
        tile_manager: TileManager,
        grid_size: int = 16,
        method: Literal["Loop", "Vectorized"] = "Vectorized",
    ) -> None:
        if not isinstance(tile_manager, TileManager):
            raise TypeError(f"Expected TileManager, got {type(tile_manager)}")

        if len(tile_manager) == 0:
            raise ValueError("TileManager has no tiles loaded")

        if method not in ("Loop", "Vectorized"):
            raise ValueError(f"Method must be 'Loop' or 'Vectorized', got {method}")

        self.tile_manager = tile_manager
        self.grid_size = grid_size
        self.method = method

    # ------------------------------------------------------------------
    # Matching methods
    # ------------------------------------------------------------------

    def match_tiles_loop(
        self,
        img: np.ndarray,
        resized_tiles: np.ndarray,
        tile_features: np.ndarray,
    ) -> np.ndarray:
        """
        Match tiles using a nested loop over the grid.
        """
        h, w = img.shape[:2]
        mosaic = np.zeros_like(img)

        for y in range(0, h, self.grid_size):
            for x in range(0, w, self.grid_size):
                cell = img[y:y + self.grid_size, x:x + self.grid_size]
                cell_avg = avg_color(cell)

                distances = np.linalg.norm(tile_features - cell_avg, axis=1)
                best_idx = int(np.argmin(distances))

                mosaic[y:y + self.grid_size, x:x + self.grid_size] = resized_tiles[best_idx]

        return mosaic

    def match_tiles_vectorized(
        self,
        img: np.ndarray,
        resized_tiles: np.ndarray,
        tile_features: np.ndarray,
    ) -> np.ndarray:
        """
        Match tiles using vectorized grid extraction and distance computation.
        """
        h, w = img.shape[:2]
        n_blocks_h = h // self.grid_size
        n_blocks_w = w // self.grid_size

        img_truncated = img[
            : n_blocks_h * self.grid_size,
            : n_blocks_w * self.grid_size,
        ]

        # Extract blocks in a vectorized fashion
        blocks = (
            img_truncated.reshape(
                n_blocks_h,
                self.grid_size,
                n_blocks_w,
                self.grid_size,
                3,
            )
            .swapaxes(1, 2)
            .reshape(-1, self.grid_size, self.grid_size, 3)
        )

        # Compute average color per block
        block_avgs = blocks.mean(axis=(1, 2))

        # Vectorized distances: (num_blocks, num_tiles)
        distances = np.linalg.norm(
            block_avgs[:, None, :] - tile_features[None, :, :],
            axis=2,
        )

        best_tile_idxs = np.argmin(distances, axis=1)
        tiles_selected = resized_tiles[best_tile_idxs]

        # Reassemble mosaic
        mosaic = tiles_selected.reshape(
            n_blocks_h,
            n_blocks_w,
            self.grid_size,
            self.grid_size,
            3,
        )
        mosaic = mosaic.swapaxes(1, 2).reshape(
            n_blocks_h * self.grid_size,
            n_blocks_w * self.grid_size,
            3,
        )

        return mosaic

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def create_mosaic(
        self,
        image: np.ndarray,
        n_colors: int = 0,
        return_intermediates: bool = False,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Create a mosaic from an input image.

        The processing time returned in stats["processing_time"] measures the
        full pipeline inside this function.

        Parameters
        ----------
        image : np.ndarray
            Input RGB image with shape (H, W, 3).
        n_colors : int
            Number of colors for optional quantization (0 disables it).
        return_intermediates : bool
            If True, additional intermediate images are included in the stats dict.

        Returns
        -------
        mosaic : np.ndarray
            The reconstructed mosaic image.
        stats : dict
            Contains timing, quality metrics, dimensions, and optionally intermediates.
        """

        # Start full-pipeline timing
        start_time = time.time()

        # Preprocessing: alignment, resizing, optional quantization
        processed_img, original_resized, orig_dims, new_dims = prepare_image_for_grid(
            image,
            self.grid_size,
            n_colors,
        )

        # Tile resizing and feature extraction (cached in TileManager)
        resized_tiles = self.tile_manager.get_resized_tiles(self.grid_size)
        tile_features = self.tile_manager.get_tile_features()

        # Matching step
        if self.method == "Loop":
            mosaic = self.match_tiles_loop(processed_img, resized_tiles, tile_features)
        else:
            mosaic = self.match_tiles_vectorized(processed_img, resized_tiles, tile_features)

        # Similarity metrics
        mse = float(
            np.mean(
                (original_resized.astype(np.float32) - mosaic.astype(np.float32)) ** 2
            )
        )

        gray_orig = cv2.cvtColor(original_resized, cv2.COLOR_RGB2GRAY)
        gray_mosaic = cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY)
        ssim_val = float(ssim_func(gray_orig, gray_mosaic, data_range=255))

        if mse == 0:
            psnr = float("inf")
        else:
            psnr = float(10 * np.log10((255.0 ** 2) / mse))

        # Intermediate visualizations (segmented and grid overlay)
        grid_overlay = None
        segmented = None

        if return_intermediates:
            # Mosaic with grid overlay
            grid_overlay = mosaic.copy()
            h_m, w_m = mosaic.shape[:2]
            for y in range(0, h_m, self.grid_size):
                cv2.line(grid_overlay, (0, y), (w_m, y), (0, 255, 0), 1)
            for x in range(0, w_m, self.grid_size):
                cv2.line(grid_overlay, (x, 0), (x, h_m), (0, 255, 0), 1)

            # Segmented average-color representation of the processed input
            segmented = np.zeros_like(processed_img)
            h_p, w_p = processed_img.shape[:2]
            for y in range(0, h_p, self.grid_size):
                for x in range(0, w_p, self.grid_size):
                    square = processed_img[y:y + self.grid_size, x:x + self.grid_size]
                    avg = square.mean(axis=(0, 1)).astype(np.uint8)
                    segmented[y:y + self.grid_size, x:x + self.grid_size] = avg

        # Stop full-pipeline timing
        elapsed_time = time.time() - start_time

        stats: Dict = {
            "processing_time": elapsed_time,
            "method": self.method,
            "grid_size": self.grid_size,
            "original_dimensions": orig_dims,
            "processed_dimensions": new_dims,
            "n_tiles_used": len(self.tile_manager),
            "mse": mse,
            "ssim": ssim_val,
            "psnr": psnr,
        }

        if return_intermediates:
            stats["original_resized"] = original_resized
            stats["processed_input"] = processed_img
            stats["mosaic_with_grid"] = grid_overlay
            stats["segmented"] = segmented

        return mosaic, stats

    def set_grid_size(self, grid_size: int) -> None:
        """Update the grid size."""
        self.grid_size = grid_size

    def set_method(self, method: Literal["Loop", "Vectorized"]) -> None:
        """Update the reconstruction method."""
        if method not in ("Loop", "Vectorized"):
            raise ValueError("Method must be 'Loop' or 'Vectorized'")
        self.method = method

    def __repr__(self) -> str:
        return (
            f"MosaicBuilder(grid_size={self.grid_size}, "
            f"method='{self.method}', tiles={len(self.tile_manager)})"
        )
