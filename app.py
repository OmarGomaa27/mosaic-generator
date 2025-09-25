import cv2
import numpy as np
import gradio as gr
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# -------------------------
# Load or generate tiles
# -------------------------
def load_tiles(tile_size=32, num_tiles=6):
    tiles = []
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255)
    ]
    for c in colors[:num_tiles]:
        tile = np.full((tile_size, tile_size, 3), c, dtype=np.uint8)
        tiles.append(tile)
    return tiles

TILE_SIZE = 32
TILES = load_tiles(TILE_SIZE)

# -------------------------
# Metrics
# -------------------------
def calculate_metrics(original, mosaic):
    try:
        mse_val = np.mean((original.astype("float") - mosaic.astype("float")) ** 2)
        ssim_val = ssim(original, mosaic, channel_axis=2)
        return mse_val, ssim_val
    except Exception:
        return None, None

# -------------------------
# Loop-based mosaic
# -------------------------
def mosaic_loop(img, grid_size):
    h, w, _ = img.shape
    out = np.zeros_like(img)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = img[y:y+grid_size, x:x+grid_size]
            avg_color = block.mean(axis=(0, 1)).astype(int)
            tile = min(TILES, key=lambda t: np.sum((t.mean(axis=(0, 1)) - avg_color) ** 2))
            tile_resized = cv2.resize(tile, (grid_size, grid_size))
            out[y:y+grid_size, x:x+grid_size] = tile_resized
    return out

# -------------------------
# Vectorized mosaic
# -------------------------
def mosaic_vectorized(img, grid_size):
    h, w, _ = img.shape
    out = np.zeros_like(img)

    reshaped = img.reshape(h // grid_size, grid_size, w // grid_size, grid_size, 3)
    block_means = reshaped.mean(axis=(1, 3))

    tile_means = np.array([t.mean(axis=(0, 1)) for t in TILES])

    for by in range(block_means.shape[0]):
        for bx in range(block_means.shape[1]):
            avg_color = block_means[by, bx]
            dists = np.sum((tile_means - avg_color) ** 2, axis=1)
            idx = np.argmin(dists)
            tile = cv2.resize(TILES[idx], (grid_size, grid_size))
            y0, x0 = by * grid_size, bx * grid_size
            out[y0:y0+grid_size, x0:x0+grid_size] = tile
    return out

# -------------------------
# Grid overlay + Segmented image
# -------------------------
def draw_grid(img, grid_size):
    grid_img = img.copy()
    h, w, _ = img.shape
    for x in range(0, w, grid_size):
        cv2.line(grid_img, (x, 0), (x, h), (0, 0, 0), 1)
    for y in range(0, h, grid_size):
        cv2.line(grid_img, (0, y), (w, y), (0, 0, 0), 1)
    return grid_img

def segmented_avg(img, grid_size):
    h, w, _ = img.shape
    out = np.zeros_like(img)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = img[y:y+grid_size, x:x+grid_size]
            avg_color = block.mean(axis=(0, 1)).astype(int)
            out[y:y+grid_size, x:x+grid_size] = avg_color
    return out

# -------------------------
# Performance storage
# -------------------------
results = {"Loop": {}, "Vectorized": {}}

def plot_performance():
    fig, ax = plt.subplots()
    for method, data in results.items():
        if data:
            sizes = sorted(data.keys())
            times = [data[s] for s in sizes]
            ax.plot(sizes, times, marker="o", label=method)
    ax.set_xlabel("Grid Size")
    ax.set_ylabel("Time (s)")
    ax.set_title("Performance Comparison")
    ax.legend()
    fig_path = "performance.png"
    plt.savefig(fig_path)
    plt.close(fig)
    return fig_path

# -------------------------
# Main pipeline
# -------------------------
def process(image, grid_size, method):
    image = cv2.resize(image, (256, 256))

    start = time.time()
    if method == "Loop":
        mosaic = mosaic_loop(image, grid_size)
    else:
        mosaic = mosaic_vectorized(image, grid_size)
    elapsed = time.time() - start

    results[method][grid_size] = elapsed

    mse_val, ssim_val = calculate_metrics(image, mosaic)
    metrics_text = f"MSE: {mse_val:.2f}, SSIM: {ssim_val:.4f}" if mse_val else "Metrics unavailable"

    grid_img = draw_grid(image, grid_size)
    segmented_img = segmented_avg(image, grid_size)
    perf_plot = plot_performance()

    return image, grid_img, segmented_img, mosaic, metrics_text, perf_plot

# -------------------------
# Gradio UI
# -------------------------
with gr.Blocks() as demo:
    gr.Markdown("## Interactive Image Mosaic Generator")

    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Upload Image")
            grid_slider = gr.Slider(8, 64, value=32, step=8, label="Grid Size")
            method_dd = gr.Dropdown(["Loop", "Vectorized"], value="Loop", label="Method")
            run_btn = gr.Button("Generate Mosaic")

        with gr.Column():
            orig_out = gr.Image(label="Original")
            grid_out = gr.Image(label="Mosaic with Grid")
            seg_out = gr.Image(label="Segmented (Avg Color)")
            final_out = gr.Image(label="Final Mosaic")
            metrics_out = gr.Label(label="Metrics")
            perf_out = gr.Image(label="Performance Chart")

    run_btn.click(
        process,
        inputs=[inp, grid_slider, method_dd],
        outputs=[orig_out, grid_out, seg_out, final_out, metrics_out, perf_out]
    )

if __name__ == "__main__":
    demo.launch()
