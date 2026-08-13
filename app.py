"""
Interactive Gradio interface for the Mosaic Generator.

Optimized for Hugging Face Spaces deployment using:
- Chart caching to avoid redundant matplotlib operations
- Single-pass tile loading at startup
- Minimal overhead within the main processing loop
"""

import os
import gradio as gr
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for remote deployment
import matplotlib.pyplot as plt
from typing import Tuple, Optional

from mosaic_generator import TileManager, MosaicBuilder
from mosaic_generator.config import (
    TILE_FOLDER,
    DEFAULT_GRID_SIZE,
    MIN_GRID_SIZE,
    MAX_GRID_SIZE,
    GRID_SIZE_STEP,
    DEFAULT_N_COLORS,
    MIN_N_COLORS,
    MAX_N_COLORS,
)
from mosaic_generator.metrics import format_metrics

# =======================================================
# Tile loading (performed once at startup)
# =======================================================
print("Loading tiles...")
tile_manager = TileManager(TILE_FOLDER)
print(f"Tiles loaded: {len(tile_manager)}")

# Performance tracking for runtime analysis
performance_history = {"Loop": {}, "Vectorized": {}}

# Chart cache for avoiding unnecessary plot regeneration
_chart_cache = {"path": None, "hash": None}


def generate_performance_chart() -> Optional[str]:
    """
    Generate a runtime comparison chart for Loop vs Vectorized methods.

    The function uses a simple hashing mechanism to detect whether the chart
    requires regeneration. If the data has not changed, the cached version
    is returned.
    """
    if not any(performance_history.values()):
        return None

    data_hash = str(sorted(performance_history.items()))

    if _chart_cache["hash"] == data_hash and _chart_cache["path"]:
        return _chart_cache["path"]

    plt.figure(figsize=(8, 6))

    for method, results in performance_history.items():
        if results:
            grid_sizes = sorted(results.keys())
            times = [results[g] for g in grid_sizes]
            plt.plot(grid_sizes, times, marker="o", label=method, linewidth=2, markersize=8)

    plt.xlabel("Grid Size", fontsize=12)
    plt.ylabel("Processing Time (seconds)", fontsize=12)
    plt.title("Performance Comparison: Loop vs Vectorized", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    chart_path = "runtime_chart.png"
    plt.savefig(chart_path, dpi=100)
    plt.close()

    _chart_cache["path"] = chart_path
    _chart_cache["hash"] = data_hash
    return chart_path


def process_mosaic(
    image: np.ndarray,
    grid_size: int,
    method: str,
    n_colors: int,
) -> Tuple:
    """
    Process the uploaded image and construct a mosaic.

    The underlying MosaicBuilder.create_mosaic method measures the full
    pipeline: preprocessing, tile matching, metrics, and visualization.
    """
    if image is None:
        placeholder = "No image uploaded."
        return None, None, None, None, placeholder, placeholder, "0.000s", None

    try:
        builder = MosaicBuilder(
            tile_manager=tile_manager,
            grid_size=grid_size,
            method=method,
        )

        mosaic, stats = builder.create_mosaic(
            image,
            n_colors=n_colors,
            return_intermediates=True,
        )

        performance_history[method][grid_size] = stats["processing_time"]

        orig_h, orig_w = stats["original_dimensions"]
        new_h, new_w = stats["processed_dimensions"]

        mse_text = (
            f"MSE: {stats['mse']:.2f}\n"
            f"Original: {orig_h}×{orig_w}\n"
            f"Resized: {new_h}×{new_w}\n"
            f"Grid: {grid_size}×{grid_size}"
        )

        ssim_text = f"SSIM: {stats['ssim']:.4f}\nPSNR: {stats['psnr']:.2f} dB"
        time_text = f"{stats['processing_time']:.3f}s"

        chart_path = generate_performance_chart()

        return (
            stats["original_resized"],
            stats["segmented"],
            stats["mosaic_with_grid"],
            mosaic,
            mse_text,
            ssim_text,
            time_text,
            chart_path,
        )

    except Exception as exc:
        error_msg = f"Error: {str(exc)}"
        print("Error during mosaic processing:", exc)
        import traceback
        traceback.print_exc()
        return None, None, None, None, error_msg, error_msg, error_msg, None


# =======================================================
# Gradio User Interface
# =======================================================

with gr.Blocks(title="Interactive Mosaic Generator") as app:
    gr.Markdown(
        """
        # Interactive Photo Mosaic Generator

        This application constructs image mosaics using tiled image datasets.
        Both a loop-based baseline and a vectorized optimized method are
        available for comparison.

        ## Key Features
        - Full-pipeline timing for fair performance evaluation
        - Vectorized matching using NumPy broadcasting
        - Optional color quantization
        - Real-time quality metrics (MSE, SSIM, PSNR)
        """
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="numpy", label="Upload Image", height=300)

            grid_size = gr.Slider(
                minimum=MIN_GRID_SIZE,
                maximum=MAX_GRID_SIZE,
                step=GRID_SIZE_STEP,
                value=DEFAULT_GRID_SIZE,
                label="Grid Size",
            )

            method = gr.Dropdown(
                choices=["Loop", "Vectorized"],
                value="Vectorized",
                label="Method",
            )

            n_colors = gr.Slider(
                minimum=MIN_N_COLORS,
                maximum=MAX_N_COLORS,
                step=1,
                value=DEFAULT_N_COLORS,
                label="Color Quantization",
            )

            generate_btn = gr.Button("Generate Mosaic", variant="primary")

        with gr.Column():
            with gr.Row():
                time_output = gr.Textbox(label="Processing Time (Full Pipeline)", interactive=False)
                mse_output = gr.Textbox(label="MSE & Dimensions", interactive=False)
                ssim_output = gr.Textbox(label="Similarity Metrics", interactive=False)

    gr.Markdown("## Results")

    with gr.Row():
        original_output = gr.Image(label="Original (Resized)")
        segmented_output = gr.Image(label="Segmented (Average Colors)")

    with gr.Row():
        grid_output = gr.Image(label="Mosaic with Grid")
        mosaic_output = gr.Image(label="Final Mosaic")

    chart_output = gr.Image(type="filepath", label="Performance Chart", height=300)

    gr.Markdown(
        f"""
        ### System Information
        - Tiles loaded: {len(tile_manager)}
        - Tile directory: `{TILE_FOLDER}`

        ### Metric Notes
        - **MSE** measures per-pixel error.
        - **SSIM** measures perceptual similarity.
        - **PSNR** quantifies reconstruction quality in decibels.

        ### Performance Notes
        - Vectorized mode offers substantial speed improvements.
        - Larger grid sizes reduce processing time at the cost of detail.
        - Initial run may be slower because tiles are loaded and cached.
        """
    )

    generate_btn.click(
        fn=process_mosaic,
        inputs=[input_image, grid_size, method, n_colors],
        outputs=[
            original_output,
            segmented_output,
            grid_output,
            mosaic_output,
            mse_output,
            ssim_output,
            time_output,
            chart_output,
        ],
    )

if __name__ == "__main__":
    print("=" * 60)
    print("Starting Mosaic Generator (Optimized Version)")
    print(f"Tile directory: {TILE_FOLDER}")
    print(f"Tiles loaded: {len(tile_manager)}")
    print("=" * 60)
    app.launch()
