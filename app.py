import cv2
import numpy as np
import os
import gradio as gr
import time
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim  # for SSIM

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")             # Folder with tiles
GRID_DEFAULT = 16                                           # Default grid size
PERF_IMAGE = os.path.join(SCRIPT_DIR, "images", "performance_test.jpg")  # Image for performance analysis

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

# --- Mosaic generation function ---
def generate_mosaic(image, grid_size=GRID_DEFAULT, show_grid=True):
    if image is None:
        return None, None, None, "No image", "No image", "0 sec", None

    main_rgb = image.copy()

    # Resize to multiples of grid_size
    h, w, _ = main_rgb.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(main_rgb, (w, h))

    # Measure mosaic building time
    start_time = time.time()

    # Resize tiles to match grid_size
    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    resized_avgs = [avg_color(t) for t in resized_tiles]

    # Build mosaic
    mosaic = main_rgb.copy()
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            square_avg = avg_color(square)
            distances = [np.linalg.norm(square_avg - t) for t in resized_avgs]
            best_tile_idx = np.argmin(distances)
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best_tile_idx]

    elapsed_time = time.time() - start_time

    # Grid overlay
    grid_rgb = mosaic.copy()
    if show_grid:
        for y in range(0, h, grid_size):
            cv2.line(grid_rgb, (0, y), (w, y), (0, 255, 0), 1)
        for x in range(0, w, grid_size):
            cv2.line(grid_rgb, (x, 0), (x, h), (0, 255, 0), 1)

    # Performance metrics
    mse_val = np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    # --- Generate performance chart inline ---
    grid_sizes = [16, 32, 64]
    times = []
    for gs in grid_sizes:
        _, _, _, _, _, elapsed_time_gs, _ = generate_mosaic_nochart(image, grid_size=gs, show_grid=False)
        elapsed_val = float(elapsed_time_gs.split()[0])
        times.append(elapsed_val)

    plt.figure()
    plt.plot(grid_sizes, times, marker='o', linestyle='-', color='blue')
    plt.xlabel("Grid Size")
    plt.ylabel("Processing Time (sec)")
    plt.title("Mosaic Generator Performance vs Grid Size")
    plt.grid(True)
    chart_path = os.path.join(SCRIPT_DIR, "performance_chart.png")
    plt.savefig(chart_path)
    plt.close()

    return main_rgb, grid_rgb, mosaic, f"MSE: {mse_val:.2f}", f"SSIM: {ssim_val:.4f}", f"{elapsed_time:.3f} sec", chart_path

# Helper version without recursive charting
def generate_mosaic_nochart(image, grid_size=GRID_DEFAULT, show_grid=True):
    if image is None:
        return None, None, None, "No image", "No image", "0 sec", None

    main_rgb = image.copy()
    h, w, _ = main_rgb.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(main_rgb, (w, h))

    start_time = time.time()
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

    elapsed_time = time.time() - start_time
    mse_val = np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )
    return main_rgb, mosaic, mosaic, f"MSE: {mse_val:.2f}", f"SSIM: {ssim_val:.4f}", f"{elapsed_time:.3f} sec", None

# --- Gradio Interface ---
app = gr.Interface(
    fn=generate_mosaic,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Checkbox(label="Show Grid", value=True)
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Mosaic with Grid"),
        gr.Image(label="Final Mosaic"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time"),
        gr.Image(label="Performance Chart")   # NEW OUTPUT
    ],
    title="Interactive Mosaic Generator",
    description="Upload an image and see: original, grid overlay, mosaic built from tiles, performance metrics, and elapsed time!"
)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
