import cv2
import numpy as np
import os
import gradio as gr
import time
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim  # for SSIM

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")       # Folder with tiles
GRID_DEFAULT = 16                                     # Default grid size

# --- Load tiles once and convert to RGB ---
tiles = []
for file in sorted(os.listdir(TILE_FOLDER)):
    if file.lower().endswith((".jpg", ".png")):
        tile_path = os.path.join(TILE_FOLDER, file)
        tile = cv2.imread(tile_path)
        if tile is not None:
            tile = cv2.resize(tile, (GRID_DEFAULT, GRID_DEFAULT))
            tile = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
            tiles.append(tile)

if not tiles:
    raise FileNotFoundError("⚠️ No tiles found in 'tiles/' folder!")

# --- Helper function ---
def avg_color(img):
    return img.mean(axis=(0, 1))

tile_avgs = [avg_color(t) for t in tiles]

# --- Global performance data store ---
performance_data = {"Loop": None, "Vectorized": None}

# --- Loop method ---
def mosaic_loop(main_rgb, grid_size):
    h, w, _ = main_rgb.shape
    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    resized_avgs = [avg_color(t) for t in resized_tiles]

    mosaic = main_rgb.copy()
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            square_avg = avg_color(square)
            distances = [np.linalg.norm(square_avg - t) for t in resized_avgs]
            best_tile_idx = np.argmin(distances)
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best_tile_idx]
    return mosaic

# --- Vectorized method ---
def mosaic_vectorized(main_rgb, grid_size):
    h, w, _ = main_rgb.shape
    resized_tiles = np.array([cv2.resize(t, (grid_size, grid_size)) for t in tiles])
    resized_avgs = np.array([avg_color(t) for t in resized_tiles])

    out = np.zeros_like(main_rgb)
    # reshape into grid cells
    reshaped = main_rgb.reshape(h // grid_size, grid_size, w // grid_size, grid_size, 3)
    reshaped = reshaped.swapaxes(1, 2)  # shape: (rows, cols, gs, gs, 3)

    for row in range(reshaped.shape[0]):
        for col in range(reshaped.shape[1]):
            square = reshaped[row, col]
            square_avg = square.mean(axis=(0, 1))
            distances = np.linalg.norm(resized_avgs - square_avg, axis=1)
            best_idx = np.argmin(distances)
            out[row*grid_size:(row+1)*grid_size,
                col*grid_size:(col+1)*grid_size] = resized_tiles[best_idx]
    return out

# --- Segmentation (average-color image) ---
def segment_avg_color(main_rgb, grid_size):
    h, w, _ = main_rgb.shape
    segmented = np.zeros_like(main_rgb)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            color = avg_color(square).astype(np.uint8)
            segmented[y:y+grid_size, x:x+grid_size] = color
    return segmented

# --- Main mosaic generator ---
def generate_mosaic(image, grid_size=GRID_DEFAULT, method="Loop"):
    if image is None:
        return None, None, None, None, "No image", "No image", "0 sec"

    # Resize to multiples of grid_size
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

    # Segment avg-color image
    segmented = segment_avg_color(main_rgb, grid_size)

    # Measure time + run method
    start_time = time.time()
    if method == "Loop":
        mosaic = mosaic_loop(main_rgb, grid_size)
    else:
        mosaic = mosaic_vectorized(main_rgb, grid_size)
    elapsed_time = time.time() - start_time

    # Metrics
    mse_val = np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    # --- Update performance data ---
    grid_sizes = [16, 32, 64]
    times = []
    for gs in grid_sizes:
        start = time.time()
        if method == "Loop":
            _ = mosaic_loop(main_rgb, gs)
        else:
            _ = mosaic_vectorized(main_rgb, gs)
        times.append(time.time() - start)

    performance_data[method] = (grid_sizes, times)

    # --- Plot cumulative chart ---
    plt.figure()
    for m, data in performance_data.items():
        if data is not None:
            plt.plot(data[0], data[1], marker='o', label=m)
    plt.xlabel("Grid Size")
    plt.ylabel("Processing Time (sec)")
    plt.title("Performance vs Grid Size")
    plt.legend()
    chart_path = "performance_chart.png"
    plt.savefig(chart_path)
    plt.close()

    return main_rgb, segmented, mosaic, chart_path, f"MSE: {mse_val:.2f}", f"SSIM: {ssim_val:.4f}", f"{elapsed_time:.3f} sec"

# --- Gradio Interface ---
app = gr.Interface(
    fn=generate_mosaic,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Dropdown(["Loop", "Vectorized"], value="Loop", label="Method")
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Final Mosaic"),
        gr.Image(label="Performance Chart"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time")
    ],
    title="Interactive Mosaic Generator",
    description="Upload an image → see original, segmented avg-color, final mosaic, performance metrics, and cumulative performance chart across methods."
)

if __name__ == "__main__":
    app.launch()
