import os
import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
import gradio as gr
from skimage.metrics import structural_similarity as ssim

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")
GRID_DEFAULT = 16
PERF_IMAGE = os.path.join("images", "performance_test.jpg")

# --- Load tiles once ---
tiles = []
for file in sorted(os.listdir(TILE_FOLDER)):
    if file.lower().endswith((".jpg", ".png")):
        img = cv2.imread(os.path.join(TILE_FOLDER, file))
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tiles.append(img)
if not tiles:
    raise FileNotFoundError("⚠️ No tiles found in 'tiles/' folder!")

# --- Helpers ---
def avg_color(img):
    return img.mean(axis=(0, 1))

def overlay_grid(img, grid_size):
    out = img.copy()
    h, w, _ = out.shape
    for y in range(0, h, grid_size):
        cv2.line(out, (0, y), (w, y), (0, 255, 0), 1)
    for x in range(0, w, grid_size):
        cv2.line(out, (x, 0), (x, h), (0, 255, 0), 1)
    return out

# --- Loop-based mosaic ---
def mosaic_loop(image, grid_size, show_grid):
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    tile_avgs = [avg_color(t) for t in resized_tiles]

    start = time.time()
    mosaic = main_rgb.copy()
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = main_rgb[y:y+grid_size, x:x+grid_size]
            block_avg = avg_color(block)
            dists = [np.linalg.norm(block_avg - ta) for ta in tile_avgs]
            best = np.argmin(dists)
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best]
    elapsed = time.time() - start

    if show_grid:
        mosaic = overlay_grid(mosaic, grid_size)

    return main_rgb, mosaic, elapsed

# --- Vectorized mosaic ---
def mosaic_vectorized(image, grid_size, show_grid):
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

    gh, gw = h // grid_size, w // grid_size
    resized_tiles = np.stack([cv2.resize(t, (grid_size, grid_size)) for t in tiles])
    tile_avgs = resized_tiles.mean(axis=(1, 2))  # (T, 3)

    start = time.time()
    cells = main_rgb.reshape(gh, grid_size, gw, grid_size, 3).transpose(0,2,1,3,4)
    cell_avgs = cells.mean(axis=(2,3)).reshape(-1, 3)  # (N, 3)

    dists = ((cell_avgs[:,None,:] - tile_avgs[None,:,:])**2).sum(axis=2)
    best = np.argmin(dists, axis=1)

    chosen = resized_tiles[best]  # (N, g, g, 3)
    mosaic = chosen.reshape(gh, gw, grid_size, grid_size, 3).transpose(0,2,1,3,4)
    mosaic = mosaic.reshape(h, w, 3).astype(np.uint8)
    elapsed = time.time() - start

    if show_grid:
        mosaic = overlay_grid(mosaic, grid_size)

    return main_rgb, mosaic, elapsed

# --- Performance data ---
perf_data = {"Loop": {}, "Vectorized": {}}

def plot_performance():
    plt.figure()
    for method, data in perf_data.items():
        if data:
            xs = sorted(data.keys())
            ys = [data[x] for x in xs]
            plt.plot(xs, ys, marker='o', label=method)
    plt.xlabel("Grid Size")
    plt.ylabel("Time (sec)")
    plt.title("Performance: Loop vs Vectorized")
    plt.legend()
    path = "perf_chart.png"
    plt.savefig(path)
    plt.close()
    chart = cv2.imread(path)
    return cv2.cvtColor(chart, cv2.COLOR_BGR2RGB)

# --- Gradio wrapper ---
def run(image, grid_size, show_grid, method):
    if image is None:
        return None, None, None, "No image", "No image", "0.0 sec"

    if method == "Loop":
        orig, mosaic, elapsed = mosaic_loop(image, grid_size, show_grid)
    else:
        orig, mosaic, elapsed = mosaic_vectorized(image, grid_size, show_grid)

    mse_val = np.mean((orig.astype(np.float32) - mosaic.astype(np.float32))**2)
    ssim_val = ssim(
        cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    perf_data[method][grid_size] = elapsed
    chart = plot_performance()

    return orig, mosaic, chart, f"MSE: {mse_val:.2f}", f"SSIM: {ssim_val:.4f}", f"{elapsed:.3f} sec"

# --- Gradio app ---
app = gr.Interface(
    fn=run,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Checkbox(label="Show Grid", value=True),
        gr.Dropdown(["Loop", "Vectorized"], value="Vectorized", label="Method"),
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Mosaic"),
        gr.Image(label="Performance Chart"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time"),
    ],
    title="Mosaic Generator (Loop vs Vectorized)",
    description="Upload an image, choose grid size and method, and compare Loop vs Vectorized performance."
)

if __name__ == "__main__":
    app.launch()
