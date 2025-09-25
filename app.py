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
PERF_IMAGE = os.path.join("images", "performance_test.jpg") # Image for performance analysis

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

# --- Helper functions ---
def avg_color(img):
    return img.mean(axis=(0, 1))

tile_avgs = [avg_color(t) for t in tiles]

# --- Loop-based mosaic generation ---
def generate_mosaic_loop(image, grid_size):
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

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

    return mosaic, main_rgb

# --- Vectorized mosaic generation ---
def generate_mosaic_vectorized(image, grid_size):
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

    resized_tiles = np.array([cv2.resize(t, (grid_size, grid_size)) for t in tiles])
    resized_avgs = np.array([avg_color(t) for t in resized_tiles])

    mosaic = np.zeros_like(main_rgb)

    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            square_avg = avg_color(square)
            distances = np.linalg.norm(resized_avgs - square_avg, axis=1)
            best_tile_idx = np.argmin(distances)
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best_tile_idx]

    return mosaic, main_rgb

# --- Main function for Gradio ---
def generate_mosaic(image, grid_size=GRID_DEFAULT, method="Loop"):
    if image is None:
        return None, None, None, "No image", "No image", "0 sec"

    start_time = time.time()

    if method == "Loop":
        mosaic, main_rgb = generate_mosaic_loop(image, grid_size)
    else:
        mosaic, main_rgb = generate_mosaic_vectorized(image, grid_size)

    elapsed_time = time.time() - start_time

    # Segmented (avg color) image
    h, w, _ = main_rgb.shape
    segmented = np.zeros_like(main_rgb)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            color = avg_color(square).astype(np.uint8)
            segmented[y:y+grid_size, x:x+grid_size] = color

    # Grid overlay for visualization
    grid_rgb = mosaic.copy()
    for y in range(0, h, grid_size):
        cv2.line(grid_rgb, (0, y), (w, y), (0, 255, 0), 1)
    for x in range(0, w, grid_size):
        cv2.line(grid_rgb, (x, 0), (x, h), (0, 255, 0), 1)

    # Metrics
    mse_val = np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    return main_rgb, grid_rgb, segmented, mosaic, f"MSE: {mse_val:.2f}", f"SSIM: {ssim_val:.4f}", f"{elapsed_time:.3f} sec"

# --- Step 6: Benchmarking function ---
def benchmark_performance(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Could not load {image_path}. Skipping performance analysis.")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    grid_sizes = [16, 32, 64]
    methods = ["Loop", "Vectorized"]
    results = {m: [] for m in methods}

    for method in methods:
        for gs in grid_sizes:
            start = time.time()
            if method == "Loop":
                generate_mosaic_loop(image, gs)
            else:
                generate_mosaic_vectorized(image, gs)
            elapsed = time.time() - start
            results[method].append(elapsed)
            print(f"{method} - Grid {gs}: {elapsed:.3f} sec")

    # Plot results
    plt.figure()
    for method in methods:
        plt.plot(grid_sizes, results[method], marker='o', label=method)
    plt.xlabel("Grid Size")
    plt.ylabel("Processing Time (sec)")
    plt.title("Performance Comparison: Loop vs Vectorized")
    plt.legend()
    plt.grid(True)
    plt.savefig("performance_comparison.png")
    plt.close()
    print("Performance comparison chart saved as performance_comparison.png")

# Run benchmark once at startup
benchmark_performance(PERF_IMAGE)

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
        gr.Image(label="Mosaic with Grid"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Final Mosaic"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time")
    ],
    title="Interactive Mosaic Generator",
    description="Upload an image and see: original, grid overlay, segmented (avg colors), final mosaic, metrics, and runtime!"
)

if __name__ == "__main__":
    app.launch()
