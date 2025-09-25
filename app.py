import os
import io
import time
import cv2
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")  # headless (Hugging Face Spaces safe)
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# ---------- Config ----------
GRID_DEFAULT = 16
TILE_FOLDER = "tiles"  # put your mini-images here (jpg/png)

# ---------- Load tiles once ----------
def _load_tiles(folder: str):
    tiles_local = []
    if os.path.exists(folder):
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.join(folder, name)
                img = cv2.imread(p, cv2.IMREAD_COLOR)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    tiles_local.append(img)
    return tiles_local

TILES = _load_tiles(TILE_FOLDER)
if not TILES:
    # Fallback: create a tiny grayscale tile set so the app still runs.
    # Replace these with real images in /tiles for best results.
    TILES = [np.full((32, 32, 3), i, np.uint8) for i in range(0, 256, 16)]
    print("⚠️ No tiles found in 'tiles/'. Using generated grayscale tiles as a fallback.")

# ---------- Helpers ----------
def avg_color(img: np.ndarray) -> np.ndarray:
    # shape (..., H, W, 3) -> (3,)
    return img.mean(axis=(0, 1))

def fit_to_grid(image: np.ndarray, grid_size: int) -> np.ndarray:
    h, w = image.shape[:2]
    h2 = (h // grid_size) * grid_size
    w2 = (w // grid_size) * grid_size
    return cv2.resize(image, (w2, h2))

def draw_grid_overlay(image: np.ndarray, grid: int) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    for y in range(0, h, grid):
        cv2.line(out, (0, y), (w, y), (0, 255, 0), 1)
    for x in range(0, w, grid):
        cv2.line(out, (x, 0), (x, h), (0, 255, 0), 1)
    return out

# ---------- Segmented (average-color) ----------
def segmented_avg_color(image: np.ndarray, grid: int) -> np.ndarray:
    h, w = image.shape[:2]
    gh, gw = h // grid, w // grid
    cells = image.reshape(gh, grid, gw, grid, 3).transpose(0, 2, 1, 3, 4)
    cell_avgs = cells.mean(axis=(2, 3))  # (gh, gw, 3)
    seg = np.repeat(np.repeat(cell_avgs, grid, axis=0), grid, axis=1).astype(np.uint8)
    return seg

# ---------- Loop baseline (Python loops over cells, per-cell search over tiles) ----------
def mosaic_loop(image: np.ndarray, grid: int, tiles_resized: np.ndarray, tile_avgs: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    mosaic = np.empty_like(image)
    for y in range(0, h, grid):
        for x in range(0, w, grid):
            block = image[y:y+grid, x:x+grid]
            bavg = block.mean(axis=(0,1))
            # distances to every tile avg (vectorized over tiles, but loop per block)
            d = np.linalg.norm(tile_avgs - bavg, axis=1)
            best = int(np.argmin(d))
            mosaic[y:y+grid, x:x+grid] = tiles_resized[best]
    return mosaic

# ---------- Vectorized (broadcast all blocks vs all tiles at once) ----------
def mosaic_vectorized(image: np.ndarray, grid: int, tiles_resized: np.ndarray, tile_avgs: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    gh, gw = h // grid, w // grid

    # (gh, grid, gw, grid, 3) -> (gh, gw, grid, grid, 3)
    cells = image.reshape(gh, grid, gw, grid, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
    block_avgs = cells.mean(axis=(2, 3)).reshape(-1, 3)  # (N,3)

    # Broadcasting: distances (N,T)
    diff = block_avgs[:, None, :] - tile_avgs[None, :, :]
    dists = np.sum(diff * diff, axis=2)
    best_idx = np.argmin(dists, axis=1)  # (N,)

    # Pick tiles and reassemble
    chosen = tiles_resized[best_idx]                      # (N, grid, grid, 3)
    mosaic = chosen.reshape(gh, gw, grid, grid, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 3)
    return mosaic.astype(np.uint8)

# ---------- Step-6 cumulative chart store ----------
performance_store = {"Loop": None, "Vectorized": None}  # value: (sizes, times)

def update_performance_chart(method: str, image: np.ndarray):
    grid_sizes = [16, 32, 64]
    times = []
    # prepare tile set resized for each grid size at call time
    for gs in grid_sizes:
        img = fit_to_grid(image, gs)
        tiles_r = np.stack([cv2.resize(t, (gs, gs))[:, :, :3] for t in TILES]).astype(np.uint8)
        tile_avgs = tiles_r.mean(axis=(1,2))  # (T,3)

        start = time.time()
        if method == "Loop":
            _ = mosaic_loop(img, gs, tiles_r, tile_avgs)
        else:
            _ = mosaic_vectorized(img, gs, tiles_r, tile_avgs)
        times.append(time.time() - start)

    performance_store[method] = (grid_sizes, times)

    # Plot all available series
    fig, ax = plt.subplots()
    for m, series in performance_store.items():
        if series is not None:
            xs, ys = series
            ax.plot(xs, ys, marker="o", label=m)
    ax.set_title("Performance: Loop vs Vectorized")
    ax.set_xlabel("Grid Size")
    ax.set_ylabel("Time (sec)")
    ax.grid(True)
    ax.legend()
    fig_path = "performance_chart.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    return fig_path

# ---------- Gradio handler ----------
def run(image, grid_size, method):
    try:
        if image is None:
            return None, None, None, None, None, "No image", "No image", "0.000 sec"

        # Ensure np.uint8 RGB and fit to grid
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        img = fit_to_grid(image, grid_size)
        h, w = img.shape[:2]

        # Precompute tiles for THIS grid size
        tiles_resized = np.stack([cv2.resize(t, (grid_size, grid_size))[:, :, :3] for t in TILES]).astype(np.uint8)
        tile_avgs = tiles_resized.mean(axis=(1, 2))  # (T,3)

        # Views
        original = img
        grid_view = draw_grid_overlay(img, grid_size)
        segmented = segmented_avg_color(img, grid_size)

        # Mosaic (selected method)
        start = time.time()
        if method == "Loop":
            mosaic = mosaic_loop(img, grid_size, tiles_resized, tile_avgs)
        else:
            mosaic = mosaic_vectorized(img, grid_size, tiles_resized, tile_avgs)
        elapsed = time.time() - start

        # Metrics (use color SSIM; skimage>=0.19 supports channel_axis)
        mse_val = float(np.mean((original.astype(np.float32) - mosaic.astype(np.float32)) ** 2))
        ssim_val = float(ssim(original, mosaic, channel_axis=2))

        # Step-6 chart (cumulative)
        chart_path = update_performance_chart(method, image)

        return (
            original,                # Original
            grid_view,               # Grid Overlay
            segmented,               # Segmented (Avg Color)
            mosaic,                  # Final Mosaic (Tiles)
            chart_path,              # Performance Chart
            f"{mse_val:.2f}",
            f"{ssim_val:.4f}",
            f"{elapsed:.3f} sec",
        )
    except Exception as e:
        # Return safe placeholders so UI doesn't break
        err = f"Error: {e}"
        print(err)
        return None, None, None, None, None, err, err, err

# ---------- UI ----------
app = gr.Interface(
    fn=run,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Dropdown(["Vectorized", "Loop"], value="Vectorized", label="Method"),
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Grid Overlay"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Final Mosaic"),
        gr.Image(label="Performance Chart"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time"),
    ],
    title="Interactive Image Mosaic Generator",
    description=(
        "Original → Grid Overlay → Segmented (Avg Color) → Final Mosaic (Tiles) → Performance Chart → Metrics.\n"
        "Select a method and grid size; the chart accumulates the latest results for each method at 16/32/64."
    ),
)

if __name__ == "__main__":
    app.launch()
