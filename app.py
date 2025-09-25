import os
import time
import io
import cv2
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")  # headless backend for Spaces
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")
GRID_DEFAULT = 16

# --- Load tiles once ---
tiles = []
for file in sorted(os.listdir(TILE_FOLDER)):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        p = os.path.join(TILE_FOLDER, file)
        img = cv2.imread(p)
        if img is not None:
            tiles.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
if not tiles:
    raise FileNotFoundError("⚠️ No tiles found in 'tiles/' folder!")

# --- Helpers ---
def avg_color(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=(0, 1))

def fit_to_grid(image: np.ndarray, grid_size: int) -> np.ndarray:
    h, w, _ = image.shape
    h2 = (h // grid_size) * grid_size
    w2 = (w // grid_size) * grid_size
    return cv2.resize(image, (w2, h2))

def draw_plain_grid_over(image: np.ndarray, grid_size: int) -> np.ndarray:
    out = image.copy()
    h, w, _ = out.shape
    for y in range(0, h, grid_size):
        cv2.line(out, (0, y), (w, y), (0, 255, 0), 1)
    for x in range(0, w, grid_size):
        cv2.line(out, (x, 0), (x, h), (0, 255, 0), 1)
    return out

# --- Loop method (baseline) ---
def mosaic_loop(image: np.ndarray, grid_size: int):
    main_rgb = fit_to_grid(image, grid_size)
    h, w, _ = main_rgb.shape
    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    tile_avgs = np.array([avg_color(t) for t in resized_tiles])  # (T,3)

    start = time.time()

    # Segmented (avg color blocks)
    segmented = np.empty_like(main_rgb)
    # Final mosaic (tiles)
    mosaic = np.empty_like(main_rgb)

    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = main_rgb[y:y+grid_size, x:x+grid_size]
            block_avg = avg_color(block)
            segmented[y:y+grid_size, x:x+grid_size] = block_avg
            # nearest tile in RGB space
            dists = np.linalg.norm(tile_avgs - block_avg, axis=1)
            best = int(np.argmin(dists))
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best]

    elapsed = time.time() - start
    return main_rgb, segmented.astype(np.uint8), mosaic.astype(np.uint8), elapsed

# --- Vectorized method (NumPy broadcasting) ---
def mosaic_vectorized(image: np.ndarray, grid_size: int):
    main_rgb = fit_to_grid(image, grid_size)
    h, w, _ = main_rgb.shape
    gh, gw = h // grid_size, w // grid_size

    # Tiles for this grid size
    tiles_resized = np.stack([cv2.resize(t, (grid_size, grid_size)) for t in tiles], axis=0).astype(np.float32)  # (T,g,g,3)
    tile_avgs = tiles_resized.mean(axis=(1, 2))  # (T,3)

    start = time.time()

    # Cells view: (rows, g, cols, g, 3) -> (rows, cols, g, g, 3)
    cells = main_rgb.reshape(gh, grid_size, gw, grid_size, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
    cell_avgs = cells.mean(axis=(2, 3))             # (rows, cols, 3)
    cell_avgs_flat = cell_avgs.reshape(-1, 3)       # (N,3)

    # Distances (N,T)
    diff = cell_avgs_flat[:, None, :] - tile_avgs[None, :, :]
    dists = np.sum(diff * diff, axis=2)
    best = np.argmin(dists, axis=1)                 # (N,)

    # Segmented image
    segmented = np.repeat(np.repeat(cell_avgs, grid_size, axis=0), grid_size, axis=1).astype(np.uint8)

    # Assemble mosaic from chosen tiles
    chosen = tiles_resized[best]                    # (N,g,g,3)
    mosaic = chosen.reshape(gh, gw, grid_size, grid_size, 3).transpose(0, 2, 1, 3, 4)
    mosaic = mosaic.reshape(h, w, 3).astype(np.uint8)

    elapsed = time.time() - start
    return main_rgb, segmented, mosaic, elapsed

# --- Step 6: in-memory benchmark on the uploaded image ---
def benchmark_on_image(image: np.ndarray):
    """
    Runs Loop and Vectorized on grid sizes [16, 32, 64]
    and returns a Matplotlib chart as a NumPy RGB image.
    """
    grid_sizes = [16, 32, 64]
    results = {"Loop": [], "Vectorized": []}

    for gs in grid_sizes:
        # Loop
        _, _, _, t_loop = mosaic_loop(image, gs)
        results["Loop"].append(t_loop)
        # Vectorized
        _, _, _, t_vec = mosaic_vectorized(image, gs)
        results["Vectorized"].append(t_vec)

    # Plot in-memory (no filesystem writes)
    fig, ax = plt.subplots()
    ax.plot(grid_sizes, results["Loop"], marker="o", label="Loop")
    ax.plot(grid_sizes, results["Vectorized"], marker="o", label="Vectorized")
    ax.set_xlabel("Grid Size")
    ax.set_ylabel("Time (sec)")
    ax.set_title("Performance: Loop vs Vectorized (per uploaded image)")
    ax.grid(True)
    ax.legend()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    # Decode PNG buffer to NumPy RGB for Gradio
    chart_bgr = cv2.imdecode(np.frombuffer(buf.read(), np.uint8), cv2.IMREAD_COLOR)
    chart_rgb = cv2.cvtColor(chart_bgr, cv2.COLOR_BGR2RGB) if chart_bgr is not None else None
    return chart_rgb

# --- Gradio handler ---
def run(image, grid_size, method, run_benchmark):
    if image is None:
        return None, None, None, None, None, "No image", "No image", "0.000 sec"

    # Choose implementation for main outputs
    if method == "Loop":
        orig, segmented, mosaic, elapsed = mosaic_loop(image, grid_size)
    else:
        orig, segmented, mosaic, elapsed = mosaic_vectorized(image, grid_size)

    # Original + Grid (plain, no tiles)
    original_with_grid = draw_plain_grid_over(orig, grid_size)

    # Metrics vs final mosaic
    mse_val = np.mean((orig.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    # Optional Step-6 chart (Loop vs Vectorized across 16/32/64) using THIS uploaded image
    chart = benchmark_on_image(image) if run_benchmark else None

    return (
        orig,                    # Original
        original_with_grid,      # Original + Grid
        segmented,               # Segmented (Avg Color)
        mosaic,                  # Final Mosaic (tiles, no grid)
        chart,                   # Performance Chart (optional)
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
        gr.Checkbox(label="Run Step-6 Benchmark (16/32/64 for both methods)", value=False),
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Original + Grid"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Final Mosaic"),
        gr.Image(label="Performance Chart"),   # returns None unless checkbox enabled
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time"),
    ],
    title="Interactive Image Mosaic Generator (Loop vs Vectorized + Step 6)",
    description=(
        "Original → Original+Grid → Segmented (Avg Color) → Final Mosaic.\n"
        "Enable the Step-6 checkbox to benchmark Loop vs Vectorized on grid sizes 16/32/64 and see the chart."
    ),
)

if __name__ == "__main__":
    app.launch()
