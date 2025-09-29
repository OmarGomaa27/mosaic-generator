import cv2
import numpy as np
import os
import gradio as gr
import time
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from sklearn.cluster import KMeans  # color quantization

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")
GRID_DEFAULT = 16

# --- Load tiles once ---
tiles = []
for file in sorted(os.listdir(TILE_FOLDER)):
    if file.lower().endswith((".jpg", ".png")):
        tile_path = os.path.join(TILE_FOLDER, file)
        tile = cv2.imread(tile_path)
        if tile is not None:
            tile = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
            tiles.append(tile)

if not tiles:
    raise FileNotFoundError("⚠️ No tiles found in 'tiles/' folder!")

# --- Helpers ---
def avg_color(img):
    return img.mean(axis=(0, 1))

def quantize_image(img, n_colors=0):
    """Reduce colors in the image using KMeans quantization."""
    if n_colors <= 0:
        return img
    h, w, c = img.shape
    flat = img.reshape(-1, 3)
    kmeans = KMeans(n_clusters=n_colors, n_init=5, random_state=42)
    labels = kmeans.fit_predict(flat)
    new_colors = kmeans.cluster_centers_.astype(np.uint8)
    quantized = new_colors[labels].reshape(h, w, 3)
    return quantized

# Store global results for plotting
results_history = {"Loop": {}, "Vectorized": {}}

# --- Mosaic functions ---
def generate_mosaic(image, grid_size=GRID_DEFAULT, method="Loop", n_colors=0):
    if image is None:
        return None, None, None, "No image", "No image", "0 sec", None

    # Apply optional color quantization
    main_rgb = quantize_image(image.copy(), n_colors)

    h, w, _ = main_rgb.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(main_rgb, (w, h))

    # Resize tiles for grid size
    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    resized_avgs = np.array([avg_color(t) for t in resized_tiles])

    # Measure runtime
    start_time = time.time()

    if method == "Loop":
        mosaic = main_rgb.copy()
        for y in range(0, h, grid_size):
            for x in range(0, w, grid_size):
                square = main_rgb[y:y+grid_size, x:x+grid_size]
                square_avg = avg_color(square)
                distances = np.linalg.norm(resized_avgs - square_avg, axis=1)
                best_tile_idx = np.argmin(distances)
                mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best_tile_idx]

    elif method == "Vectorized":
        # Break image into blocks
        blocks = (
            main_rgb.reshape(h // grid_size, grid_size, -1, grid_size, 3)
            .swapaxes(1, 2)
            .reshape(-1, grid_size, grid_size, 3)
        )
        block_avgs = blocks.mean(axis=(1, 2))
        distances = np.linalg.norm(block_avgs[:, None, :] - resized_avgs[None, :, :], axis=2)
        best_tile_idxs = np.argmin(distances, axis=1)
        tiles_selected = np.array(resized_tiles)[best_tile_idxs]
        mosaic = tiles_selected.reshape(h // grid_size, w // grid_size, grid_size, grid_size, 3)
        mosaic = mosaic.swapaxes(1, 2).reshape(h, w, 3)

    elapsed_time = time.time() - start_time

    # Gridded image (visual guide only)
    grid_rgb = mosaic.copy()
    for y in range(0, h, grid_size):
        cv2.line(grid_rgb, (0, y), (w, y), (0, 255, 0), 1)
    for x in range(0, w, grid_size):
        cv2.line(grid_rgb, (x, 0), (x, h), (0, 255, 0), 1)

    # Segmented avg color image
    segmented = np.zeros_like(main_rgb)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            color = avg_color(square).astype(np.uint8)
            segmented[y:y+grid_size, x:x+grid_size] = color

    # Metrics
    mse_val = np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255,
    )

    # --- Update performance history ---
    results_history[method][grid_size] = elapsed_time

    # Plot graph
    plt.figure()
    for m, data in results_history.items():
        if data:  # only plot if results exist
            xs = sorted(data.keys())
            ys = [data[g] for g in xs]
            plt.plot(xs, ys, marker="o", label=m)
    plt.xlabel("Grid Size")
    plt.ylabel("Processing Time (sec)")
    plt.title("Performance vs Grid Size")
    plt.legend()
    chart_path = "runtime_chart.png"
    plt.savefig(chart_path)
    plt.close()

    return main_rgb, segmented, grid_rgb, mosaic, f"MSE: {mse_val:.2f}", f"SSIM: {ssim_val:.4f}", f"{elapsed_time:.3f} sec", chart_path

# --- Gradio Interface ---
app = gr.Interface(
    fn=generate_mosaic,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Dropdown(["Loop", "Vectorized"], value="Loop", label="Method"),
        gr.Slider(0, 32, step=1, value=0, label="Number of Colors (Quantization)"),
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Mosaic with Grid"),
        gr.Image(label="Final Mosaic"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time"),
        gr.Image(type="filepath", label="Performance Chart"),
    ],
    title="Interactive Mosaic Generator",
    description="Upload an image, choose grid size, quantization, and method. Compare Loop vs Vectorized performance over time."
)

if __name__ == "__main__":
    app.launch()

