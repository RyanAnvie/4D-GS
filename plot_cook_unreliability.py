"""Static Word figure and Spyder console preview. Run score_cook_unreliability.py first."""

import csv

import laspy
import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from estimate_cook_center_sigma import ARMS, original_cameras
from score_cook_unreliability import LABELS, RESULTS


WIDTH_CM, HEIGHT_CM = 16, 14.5
TITLE_PT, LABEL_PT, NOTE_PT = 13, 10, 9
EXPORT_DPI = 600
FRAME, CAMERA = 10, 10
TILE = 4


def frame_panels(frame, camera, image_size, risk_dir):
    width, height = image_size
    R, C, focal, pp, path = camera
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    if rgb.shape[:2] != (height, width):
        raise ValueError(f"Image dimensions disagree with calibration: {path}")
    cloud = laspy.read(risk_dir/f"frame_{frame:02d}.las")
    pc = (cloud.xyz-C) @ R.T
    ids = np.flatnonzero(pc[:, 2] > 1e-3)
    uv = pc[ids, :2]/pc[ids, 2:3]*focal + pp
    inside = (uv[:, 0]>=0) & (uv[:, 0]<=width-1) & (uv[:, 1]>=0) & (uv[:, 1]<=height-1)
    ids, uv = ids[inside], uv[inside]
    x, y = np.rint(uv).astype(int).T
    pixel = y*width + x
    order = np.argsort(pc[ids, 2], kind="stable")
    pixels, first = np.unique(pixel[order], return_index=True)
    observed = np.full(width*height, np.nan)
    observed[pixels] = cloud.risk_0_100[ids[order[first]]]
    # Median of frontmost occupied pixel samples in each tile; leave empty tiles empty.
    tiles = observed.reshape(height//TILE, TILE, width//TILE, TILE).transpose(0, 2, 1, 3)
    tiles = tiles.reshape(height//TILE, width//TILE, TILE*TILE)
    mask = np.isfinite(tiles).any(axis=2)
    risk_map = np.full(mask.shape, np.nan)
    risk_map[mask] = np.nanmedian(tiles[mask], axis=1)
    return rgb, risk_map


def make_figure():
    cameras, image_size = original_cameras()
    rgb, risk_map = frame_panels(FRAME, cameras[FRAME][CAMERA-1], image_size, RESULTS/"surface_adaptive")
    fig = Figure(figsize=(WIDTH_CM/2.54, HEIGHT_CM/2.54), dpi=100, layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 1])
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1])
    left.imshow(rgb)
    left.set_title("Source RGB", fontsize=TITLE_PT)
    left.set_xlabel(f"Frame {FRAME}, camera {CAMERA}", fontsize=LABEL_PT)
    palette = colormaps["viridis"].copy()
    palette.set_bad("#dedede")
    image = right.imshow(risk_map, cmap=palette, vmin=0, vmax=100, interpolation="nearest")
    right.set_title("GS risk map", fontsize=TITLE_PT)
    for ax in (left, right):
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(image, ax=right, location="bottom", ticks=[0, 25, 50, 75, 100], pad=.03, aspect=28)
    cb.set_label("Risk score (0-100)", fontsize=LABEL_PT)
    cb.ax.tick_params(labelsize=LABEL_PT)
    ax = fig.add_subplot(grid[1, :])
    with (RESULTS/"band_rates.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for arm, offset, name, color in zip(ARMS, [-.18, .18], ["Ordinary", "Surface"], ["#27658c", "#a4491f"]):
        by_band = {r["band"]: float(r["observed_pct"]) for r in rows
                   if r["arm"] == arm and r["group"] == "prospective_test_pooled"}
        heights = [by_band[label] for label in LABELS]
        bars = ax.bar(np.arange(4)+offset, heights, width=.34, label=name, color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=NOTE_PT, padding=2)
    ax.set_xticks(np.arange(4), ["<50", "50 to <80", "80 to <90", "90 to 100"])
    ax.set_xlabel("GS risk score", fontsize=LABEL_PT)
    ax.set_ylabel("Above OSU cutoff (%)", fontsize=LABEL_PT)
    ax.set_title("Reference check on frames 10 and 20", fontsize=TITLE_PT)
    ax.tick_params(labelsize=LABEL_PT)
    ax.margins(y=.23)
    ax.legend(loc="upper left", frameon=False, fontsize=NOTE_PT)
    ax.spines[["top","right"]].set_visible(False)
    path = RESULTS/"risk_summary.png"
    fig.savefig(path, dpi=EXPORT_DPI)
    fig.savefig(RESULTS/"risk_summary.svg", dpi=EXPORT_DPI)
    with Image.open(path) as saved:
        saved.thumbnail((900, 850), Image.Resampling.LANCZOS)
        saved.save(RESULTS/"risk_preview.png")
    return RESULTS/"risk_preview.png"


if __name__ == "__main__":
    preview = make_figure()
    print(preview)
    if "get_ipython" in globals():
        from IPython.display import Image as DisplayImage, display
        display(DisplayImage(filename=str(preview)))
