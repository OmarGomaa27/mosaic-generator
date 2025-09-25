import cv2
import numpy as np
import os
import gradio as gr
import time
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")       # Folder with tiles
GRID_DEFAULT = 16
PERF_IMAGE = os.path.join("images", "performance_test.jpg")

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

# --- Helpers ---
def avg_color(img):
    return img.mean(axis=(0, 1))

tile_avgs = [avg_color(t) for t in tiles]

# --- Persistent performance storage ---
performance_data = {"Loop": {}, "Vectorized": {}}

def update_performance_chart(method, grid_size, elapsed_time):
    performance_data[method][grid_size] = elapsed_time
    plt.figure()
    for m, results in performance_data.items():
        if results:
            xs, ys = zip(*sorted(results.items()))
            plt.plot(xs, ys, marker="o", label=m)
    plt.xlabel("Grid Size")
    plt.ylabel("Time (sec)")
    plt.title("Performance: Loop vs Vectorized")
    plt.legend()
    plt.grid(True)
    plt.savefig("performance_chart.png")
    plt.close()

# --- Main function ---
def generate_mosaic(image, grid_size=GRID_DEFAULT, method="Loop"):
    if image is None:
        return None, None, None, None, None, "No image", "No image", "0 sec"

    # --- Original (resized) ---
    main_rgb = image.copy()
    h, w, _ = main_rgb.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(main_rgb, (w, h))

    # --- Grid overlay ---
    grid_overlay = main_rgb.copy()
    for y in range(0, h, grid_size):
        cv2.line(grid_overlay, (0, y), (w, y), (0, 255, 0), 1)
    for x in range(0, w, grid_size):
        cv2.line(grid_overlay, (x, 0), (x, h), (0, 255, 0), 1)

    # --- Segmented (Avg Color) ---
    segmented = np.zeros_like(main_rgb)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = main_rgb[y:y+grid_size, x:x+grid_size]
            block_avg = avg_color(block).astype(np.uint8)
            segmented[y:y+grid_size, x:x+grid_size] = block_avg

    # --- Final Mosaic (Tiles) ---
    start_time = time.time()
    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    resized_avgs = [avg_color(t) for t in resized_tiles]

    mosaic = np.zeros_like(main_rgb)
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            square_avg = avg_color(square)
            distances = [np.linalg.norm(square_avg - t) for t in resized_avgs]
            best_idx = np.argmin(distances)
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best_idx]
    elapsed_time = time.time() - start_time

    # --- Metrics ---
    mse_val = np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    # --- Update chart ---
    update_performance_chart(method, grid_size, elapsed_time)

    return (
        main_rgb,              # Original
        grid_overlay,          # Grid overlay
        segmented,             # Segmented (Avg Color)
        mosaic,                # Final mosaic
        "performance_chart.png",  # Chart
        f"MSE: {mse_val:.2f}",
        f"SSIM: {ssim_val:.4f}",
        f"{elapsed_time:.3f} sec"
    )

# --- Gradio App ---
app = gr.Interface(
    fn=generate_mosaic,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Dropdown(["Loop", "Vectorized"], value="Loop", label="Method")
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Grid Overlay"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Final Mosaic"),
        gr.Image(label="Performance Chart"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time")
    ],
    title="Interactive Mosaic Generator",
    description="Upload an image → see original, grid overlay, segmented avg-color, final mosaic, metrics, and performance chart."
)

if __name__ == "__main__":
    app.launch()
