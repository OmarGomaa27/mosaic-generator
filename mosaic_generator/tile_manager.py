"""
Tile management for the mosaic generator.

Optimized for caching and fast tile access.
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict

from .config import SUPPORTED_FORMATS, DEFAULT_TILE_SIZE, ENABLE_CACHING
from .utils import avg_color
from .image_processor import resize_image


class TileManager:
    """
    Manages tile loading, caching, and feature extraction.
    
    Implements caching strategy from profiling_analysis.ipynb Cells 8, 10, 12, 15.
    
    Example:
        >>> manager = TileManager('tiles/')
        >>> print(f"Loaded {len(manager)} tiles")
        >>> resized_tiles = manager.get_resized_tiles(16)
    """
    
    def __init__(self, tile_directory: str, load_on_init: bool = True):
        """
        Initialize the TileManager.
        
        Parameters:
            tile_directory (str): Path to directory containing tiles
            load_on_init (bool): Whether to load tiles immediately
        """
        if not os.path.exists(tile_directory):
            raise FileNotFoundError(f"Tile directory not found: {tile_directory}")
        
        self.tile_directory = tile_directory
        self.tiles: List[np.ndarray] = []
        self.tile_features: Optional[np.ndarray] = None
        self.cache: Dict[int, np.ndarray] = {}
        
        if load_on_init:
            self.load_tiles()
    
    def load_tiles(self) -> int:
        """
        Load all tiles from the tile directory.
        
        Returns:
            int: Number of tiles loaded
        """
        self.tiles = []
        tile_features = []
        
        for filename in sorted(os.listdir(self.tile_directory)):
            if filename.lower().endswith(SUPPORTED_FORMATS):
                tile_path = os.path.join(self.tile_directory, filename)
                
                try:
                    tile = cv2.imread(tile_path)
                    if tile is None:
                        continue
                    
                    tile_rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                    
                    self.tiles.append(tile_rgb)
                    tile_features.append(avg_color(tile_rgb))
                
                except Exception as e:
                    print(f"Warning: Error loading {filename}: {e}")
                    continue
        
        if not self.tiles:
            raise ValueError(f"No valid tiles found in {self.tile_directory}")
        
        # Store features as numpy array for fast vectorized operations
        self.tile_features = np.array(tile_features, dtype=np.float32)
        
        return len(self.tiles)
    
    def get_resized_tiles(self, grid_size: int) -> np.ndarray:
        """
        Get tiles resized to specified grid size, using cache.
        
        From profiling_analysis.ipynb Cell 15 - caching optimization.
        
        Parameters:
            grid_size (int): Target size for tiles
        
        Returns:
            np.ndarray: Array of resized tiles (n_tiles, grid_size, grid_size, 3)
        """
        if not self.tiles:
            raise ValueError("No tiles loaded")
        
        # Check cache first (MAJOR speedup)
        if ENABLE_CACHING and grid_size in self.cache:
            return self.cache[grid_size]
        
        # Resize all tiles - use list comprehension for speed
        resized_tiles = [
            resize_image(tile, (grid_size, grid_size))
            for tile in self.tiles
        ]
        
        resized_array = np.array(resized_tiles, dtype=np.uint8)
        
        # Cache the result
        if ENABLE_CACHING:
            self.cache[grid_size] = resized_array
        
        return resized_array
    
    def get_tile_features(self) -> np.ndarray:
        """
        Get precomputed features (average colors) for all tiles.
        
        Returns:
            np.ndarray: Array of shape (n_tiles, 3) containing RGB averages
        """
        if self.tile_features is None:
            raise ValueError("No tile features available")
        
        return self.tile_features
    
    def clear_cache(self) -> None:
        """Clear the cache of resized tiles to free memory."""
        self.cache.clear()
    
    def __len__(self) -> int:
        """Return the number of loaded tiles."""
        return len(self.tiles)
    
    def __repr__(self) -> str:
        """String representation of TileManager."""
        return f"TileManager(tiles={len(self.tiles)}, cached_sizes={len(self.cache)})"