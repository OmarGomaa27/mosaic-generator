import cv2
import numpy as np
import os
import gradio as gr
import time
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# --- Paths and defaults ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_FOLDER = os.path.join(SCRIPT_DIR, "tiles")
GRID_DEFAULT = 16

# --- Load tiles ---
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

def avg_color(img):
    return img.mean(axis=(0, 1))

tile_avgs = [avg_color(t) for t in tiles]

# --- Mosaic (loop version) ---
def mosaic_loop(image, grid_size, show_grid):
    h, w, _ = image.shape
    h = (h // grid_size) * grid_size
    w = (w // grid_size) * grid_size
    main_rgb = cv2.resize(image, (w, h))

    start_time = time.time()

    resized_tiles = [cv2.resize(t, (grid_size, grid_size)) for t in tiles]
    resized_avgs = [avg_color(t) for t in resized_tiles]

    mosaic = main_rgb.copy()
    segmented = main_rgb.copy()

    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            square = main_rgb[y:y+grid_size, x:x+grid_size]
            square_avg = avg_color(square)

            # --- segmented (average color only) ---
            segmented[y:y+grid_size, x:x+grid_size] = square_avg

            # --- find closest tile ---
            distances = [np.linalg.norm(square_avg - t) for t in resized_avgs]
            best_tile_idx = np.argmin(distances)
            mosaic[y:y+grid_size, x:x+grid_size] = resized_tiles[best_tile_idx]

    elapsed = time.time() - start_time

    # Grid overlay
    if show_grid:
        for y in range(0, h, grid_size):
            cv2.line(mosaic, (0, y), (w, y), (0, 255, 0), 1)
            cv2.line(mosaic, (0, y), (w, y), (0, 255, 0), 1)
        for x in range(0, w, grid_size):
            cv2.line(mosaic, (x, 0), (x, h), (0, 255, 0), 1)

    mse_val = np.mean((main_rgb.astype(np.float32) - mosaic.astype(np.float32)) ** 2)
    ssim_val = ssim(
        cv2.cvtColor(main_rgb, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY),
        data_range=255
    )

    return main_rgb, segmented, mosaic, f"MSE: {mse_val:.2f}", f"SSIM: {ssim_val:.4f}", f"{elapsed:.3f} sec"

# --- Gradio Interface ---
app = gr.Interface(
    fn=mosaic_loop,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Slider(8, 64, step=8, value=GRID_DEFAULT, label="Grid Size"),
        gr.Checkbox(label="Show Grid", value=True)
    ],
    outputs=[
        gr.Image(label="Original"),
        gr.Image(label="Segmented (Avg Color)"),
        gr.Image(label="Mosaic"),
        gr.Textbox(label="MSE"),
        gr.Textbox(label="SSIM"),
        gr.Textbox(label="Elapsed Time")
    ],
    title="Interactive Mosaic Generator",
    description="Upload an image and see the segmented (average color) grid, tile mosaic, and performance metrics!"
)

if __name__ == "__main__":
    app.launch()
