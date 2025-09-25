import os
import time
import cv2
import numpy as np
import gradio as gr
from skimage.metrics import structural_similarity as ssim

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")
GRID_DEFAULT = 16

# --- Load tiles once ---
tiles = []
for file in sorted(os.listdir(TILE_FOLDER)):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        tp = os.path.join(TILE_FOLDER, file)
        img = cv2.imread(tp)
        if img is not None:
            tiles.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
if not tiles:
    raise FileNotFoundError("⚠️ No tiles found in 'tiles/' folder!")

# --- Helpers ---
def avg_color(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=(0, 1))

def draw_plain_grid_over(image: np.ndarray, grid_size: int) -> np.ndarray:
    """Draw green grid lines on top of the ORIGINAL image (no tiles)."""
    out = image.copy()
    h, w, _ = out.shape
    for y in range(0, h, grid_size):
        cv2.line(out, (0, y), (w, y), (0, 255, 0), 1)
    for x in range(0, w, grid_size):
        cv2.line(out, (x, 0), (x, h), (0, 255, 0), 1)
    return out

# --- Loop-based mosaic ---
def mosaic_loop(image: np.ndarray, grid_size: int):
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    tile_avgs = [avg_color(t) for t in resized_tiles]

    start = time.time()

    # Segmented (avg color) & final mosaic
    segmented = main_rgb.copy()
    mosaic = np.empty_like(main_rgb)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = main_rgb[y:y+grid_size, x:x+grid_size]
            block_avg = avg_color(block)
            # segmented
            segmented[y:y+grid_size, x:x+grid_size] = block_avg
            # best tile by color distance
            dists = [np.linalg.norm(block_avg - ta) for ta in tile_avgs]
            best = int(np.argmin(dists))
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best]

    elapsed = time.time() - start
    return main_rgb, segmented, mosaic, elapsed

# --- Vectorized mosaic ---
def mosaic_vectorized(image: np.ndarray, grid_size: int):
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

    gh, gw = h // grid_size, w // grid_size

    # tiles shaped for this grid size
    resized_tiles = np.stack([cv2.resize(t, (grid_size, grid_size)) for t in tiles])  # (T, g, g, 3)
    tile_avgs = resized_tiles.mean(axis=(1, 2))  # (T, 3)

    start = time.time()

    # cells -> (rows, g, cols, g, 3) -> (rows, cols, g, g, 3)
    cells = main_rgb.reshape(gh, grid_size, gw, grid_size, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
    cell_avgs = cells.mean(axis=(2, 3))                 # (rows, cols, 3)
    cell_avgs_flat = cell_avgs.reshape(-1, 3)           # (N, 3)

    # distances (N, T)
    diff = cell_avgs_flat[:, None, :] - tile_avgs[None, :, :]
    dists = np.sum(diff * diff, axis=2)
    best = np.argmin(dists, axis=1)                     # (N,)

    # segmented (avg color blocks)
    segmented = np.repeat(np.repeat(cell_avgs, grid_size, axis=0), grid_size, axis=1).astype(np.uint8)

    # final mosaic from chosen tiles
    chosen = resized_tiles[best]                        # (N, g, g, 3)
    mosaic = chosen.reshape(gh, gw, grid_size, grid_size, 3).transpose(0, 2, 1, 3, 4)
    mosaic = mosaic.reshape(h, w, 3).astype(np.uint8)

    elapsed = time.time() - start
    return main_rgb, segmented, mosaic, elapsed

# --- Gradio handler ---
def run(image, grid_size, method):
    if image is None:
        return None, None, None, None, "No image", "No image", "0.000 sec"

    # choose implementation
    if method == "Loop":
        orig, segmented, mosaic, elapsed = mosaic_loop(image, grid_size)
    else:
        orig, segmented, mosaic, elapsed = mosaic_vectorized(image, grid_size)

    # plain grid over the original (no tiles)
    original_with_grid = draw_plain_grid_over(orig, grid_size)

    # metrics vs final mosaic
    mse_val = np.mean((orig.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    return (
        orig,                               # Original
        original_with_grid,                 # Original + Grid (plain)
        segmented,                          # Segmented (Avg Color)
        mosaic,                             # Final Mosaic (tiles, no grid)
        f"MSE: {mse_val:.2f}",
        f"SSIM: {ssim_val:.4f}",
        f"{elapsed:.3f} sec"
    )

# --- Gradio app ---
app = gr.Interface(
    fn=run,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Dropdown(choices=["Vectorized", "Loop"], value="Vectorized", label="Method"),
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Original + Grid"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Final Mosaic"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time"),
    ],
    title="Interactive Image Mosaic Generator",
    description=(
        "Original → Original+Grid → Segmented (Avg Color) → Final Mosaic (tiles).\n"
        "Choose Loop or Vectorized to compare implementations; metrics are computed vs the final mosaic."
    ),
)

if __name__ == "__main__":
    app.launch()
