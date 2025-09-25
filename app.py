import gradio as gr
import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# persistent performance data
performance_history = {"Loop": [], "Vectorized": []}


# --- Utility: resize safely ---
def safe_resize(tile, size):
    tile_resized = cv2.resize(tile, size)
    if tile_resized.shape[2] > 3:
        tile_resized = tile_resized[:, :, :3]
    return tile_resized


# --- Mosaic functions ---
def mosaic_loop(img, grid_size, tiles):
    h, w, _ = img.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    mosaic = np.zeros((h, w, 3), dtype=np.uint8)

    for i in range(grid_size):
        for j in range(grid_size):
            avg_color = np.mean(
                img[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w], axis=(0, 1)
            ).astype(np.uint8)

            # pick tile by intensity
            idx = (int(avg_color.mean()) * len(tiles)) // 256
            tile = safe_resize(tiles[idx % len(tiles)], (cell_w, cell_h))

            mosaic[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w] = tile

    return mosaic


def mosaic_vectorized(img, grid_size, tiles):
    h, w, _ = img.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    mosaic = np.zeros((h, w, 3), dtype=np.uint8)

    reshaped = img[:cell_h*grid_size, :cell_w*grid_size].reshape(
        grid_size, cell_h, grid_size, cell_w, 3
    )
    avg_colors = reshaped.mean(axis=(1, 3))

    for i in range(grid_size):
        for j in range(grid_size):
            avg_color = avg_colors[i, j].astype(np.uint8)
            idx = (int(avg_color.mean()) * len(tiles)) // 256
            tile = safe_resize(tiles[idx % len(tiles)], (cell_w, cell_h))
            mosaic[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w] = tile

    return mosaic


# --- Segmented avg-color representation ---
def avg_color_segmentation(img, grid_size):
    h, w, _ = img.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    segmented = np.zeros((h, w, 3), dtype=np.uint8)

    for i in range(grid_size):
        for j in range(grid_size):
            block = img[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
            avg_color = np.mean(block, axis=(0, 1)).astype(np.uint8)
            segmented[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w] = avg_color

    return segmented


# --- Metrics ---
def compute_metrics(original, mosaic):
    h = min(original.shape[0], mosaic.shape[0])
    w = min(original.shape[1], mosaic.shape[1])
    original = original[:h, :w, :3]
    mosaic = mosaic[:h, :w, :3]

    mse_val = np.mean((original - mosaic) ** 2)
    ssim_val = ssim(original, mosaic, channel_axis=2)
    return mse_val, ssim_val


# --- Performance chart ---
def plot_performance():
    fig, ax = plt.subplots()
    for method, results in performance_history.items():
        if results:
            xs, ys = zip(*results)
            ax.plot(xs, ys, marker="o", label=method)
    ax.set_title("Performance: Loop vs Vectorized")
    ax.set_xlabel("Grid Size")
    ax.set_ylabel("Time (sec)")
    ax.legend()
    fig_path = "performance.png"
    plt.savefig(fig_path)
    plt.close(fig)
    return fig_path


# --- Main pipeline ---
def process(image, grid_size, method):
    tiles = [np.full((50, 50, 3), (i, i, i), dtype=np.uint8) for i in range(0, 256, 32)]

    start = time.time()
    if method == "Loop":
        mosaic = mosaic_loop(image, grid_size, tiles)
    else:
        mosaic = mosaic_vectorized(image, grid_size, tiles)
    elapsed = time.time() - start

    segmented = avg_color_segmentation(image, grid_size)
    mse_val, ssim_val = compute_metrics(image, mosaic)

    performance_history[method].append((grid_size, elapsed))
    chart = plot_performance()

    return image, segmented, mosaic, chart, mse_val, ssim_val, elapsed


# --- Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("## Interactive Mosaic Generator")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Upload Image")
            grid_size = gr.Slider(8, 64, step=8, value=16, label="Grid Size")
            method = gr.Dropdown(["Loop", "Vectorized"], value="Loop", label="Method")
            btn = gr.Button("Submit")

        with gr.Column():
            out_original = gr.Image(label="Original")
            out_segmented = gr.Image(label="Segmented (Avg Color)")
            out_mosaic = gr.Image(label="Final Mosaic")
            out_chart = gr.Image(label="Performance Chart")
            with gr.Row():
                mse_out = gr.Number(label="MSE")
                ssim_out = gr.Number(label="SSIM")
                elapsed_out = gr.Number(label="Elapsed Time")

    btn.click(
        fn=process,
        inputs=[inp, grid_size, method],
        outputs=[out_original, out_segmented, out_mosaic,
                 out_chart, mse_out, ssim_out, elapsed_out]
    )

if __name__ == "__main__":
    demo.launch()
