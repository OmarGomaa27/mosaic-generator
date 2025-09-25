import os
import time
import uuid
import cv2
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")  # headless backend for Hugging Face / servers
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim  # for SSIM

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")
GRID_DEFAULT = 16

# Ensure a place to write charts (prevents cache/stale file issues)
CHART_DIR = os.path.join(SCRIPT_DIR, "runtime_charts")
os.makedirs(CHART_DIR, exist_ok=True)

# --- Load tiles once and convert to RGB ---
tiles = []
for file in sorted(os.listdir(TILE_FOLDER)):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        tile_path = os.path.join(TILE_FOLDER, file)
        tile = cv2.imread(tile_path)
        if tile is not None:
            tile = cv2.resize(tile, (GRID_DEFAULT, GRID_DEFAULT))
            tile = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
            tiles.append(tile)

if not tiles:
    raise FileNotFoundError("⚠️ No tiles found in the 'tiles/' folder next to app.py.")

def avg_color(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=(0, 1))

# Precompute avgs for the base tiles (we’ll resize & recompute for the chosen grid)
base_tile_avgs = [avg_color(t) for t in tiles]

def generate_mosaic(image, grid_size=GRID_DEFAULT, show_grid=True):
    """
    Returns:
      Original (RGB), Mosaic with Grid, Final Mosaic, Performance Chart (path),
      MSE (str), SSIM (str), Elapsed Time (str)
    """
    if image is None:
        return None, None, None, None, "No image", "No image", "0 sec"

    # Gradio gives RGB
    main_rgb = image.copy()
    h, w, _ = main_rgb.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(main_rgb, (w, h))

    # Resize tiles to this grid size + recompute averages
    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    resized_avgs = [avg_color(t) for t in resized_tiles]

    # Build mosaic + time it
    start_time = time.time()
    mosaic = main_rgb.copy()
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            patch = main_rgb[y:y+grid_size, x:x+grid_size]
            patch_avg = avg_color(patch)
            # nearest by L2 on mean color (vectorized over list via Python; OK for small tile sets)
            distances = [np.linalg.norm(patch_avg - tavg) for tavg in resized_avgs]
            best = int(np.argmin(distances))
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best]
    elapsed = time.time() - start_time

    # Optional grid overlay image (draw on a copy of mosaic)
    mosaic_with_grid = mosaic.copy()
    if show_grid:
        for yy in range(0, h, grid_size):
            cv2.line(mosaic_with_grid, (0, yy), (w, yy), (0, 255, 0), 1)
        for xx in range(0, w, grid_size):
            cv2.line(mosaic_with_grid, (xx, 0), (xx, h), (0, 255, 0), 1)

    # Quality metrics (operate in RGB)
    mse_val = float(np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2))
    ssim_val = float(
        ssim(
            cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
            data_range=255
        )
    )

    # ---- Runtime chart (unique filename to avoid caching) ----
    fig = plt.figure()
    plt.bar([f"Grid {grid_size}"], [elapsed])
    plt.ylabel("Time (sec)")
    plt.title("Runtime Performance")
    chart_path = os.path.join(CHART_DIR, f"runtime_{grid_size}_{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}.png")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close(fig)

    return (
        main_rgb,
        mosaic_with_grid,
        mosaic,
        chart_path,  # show chart BEFORE metrics per your request
        f"MSE: {mse_val:.2f}",
        f"SSIM: {ssim_val:.4f}",
        f"{elapsed:.3f} sec",
    )

app = gr.Interface(
    fn=generate_mosaic,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Checkbox(label="Show Grid", value=True),
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Mosaic with Grid"),
        gr.Image(label="Final Mosaic"),
        gr.Image(label="Performance Chart"),  # chart BEFORE metrics
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time"),
    ],
    title="Interactive Mosaic Generator",
    description="Upload an image, adjust the grid size, and see the mosaic, runtime chart, and quality metrics.",
)

if __name__ == "__main__":
    # Works locally and on Hugging Face
    app.launch(server_name="0.0.0.0", server_port=7860)
