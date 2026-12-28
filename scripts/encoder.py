from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

ASSETS = Path(__file__).resolve().parents[1] / "assets"
CHECKPOINT = "facebook/dinov2-small"
ROWS, COLS, PATCH, DIM = 28, 42, 14, 384
EYE = 10, 16

BACKGROUND = "#0e1728"
INK = "#f5f8ff"
MUTED = "#b0c2dc"
WIRE = "#92aaca"
MINT = "#61edcb"
BLUE = "#80aaff"
ORANGE = "#ffb76b"
LAYERS = [
    ("#172b51", "#547dbd"),
    ("#17476a", "#579be1"),
    ("#106574", "#53c8cf"),
    ("#107b78", MINT),
]

PHOTO_TEXT = [("Input image", INK), (f"{COLS * PATCH} × {ROWS * PATCH} pixels", MUTED)]
ENCODER_TEXT = [("Vision encoder", INK), ("DINOv2-S/14", MUTED)]
VECTOR_TEXT = [("Image vector", INK), (f"{DIM} values", MUTED), ("Find similar images", MINT)]
PATCHES_TEXT = [
    ("Patch vectors", INK),
    (f"{ROWS * COLS:,} × {DIM} values", MUTED),
    ("Match regions", ORANGE),
]


def encode(photo):
    processor = AutoImageProcessor.from_pretrained(CHECKPOINT, use_fast=False)
    model = AutoModel.from_pretrained(CHECKPOINT, use_safetensors=True).eval()
    size = {"height": ROWS * PATCH, "width": COLS * PATCH}
    inputs = processor(photo, size=size, do_center_crop=False, return_tensors="pt")
    with torch.inference_mode():
        tokens = model(**inputs).last_hidden_state[0].numpy()
    return tokens[0], tokens[1:].reshape(ROWS, COLS, DIM)


def patch_similarity(patches, reference):
    norms = np.linalg.norm(patches, axis=-1, keepdims=True)
    unit = patches / norms.clip(min=1e-12)
    return unit @ unit[reference]


def canvas(width, height):
    fig = Figure(figsize=(width / 72, height / 72), facecolor=BACKGROUND)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return ax


def draw_arrow(ax, *points):
    (previous_x, _), (x, y) = points[-2:]
    if previous_x == x:
        head = [(x - 6, y - 8), (x, y), (x + 6, y - 8)]
    else:
        head = [(x - 8, y - 6), (x, y), (x - 8, y + 6)]
    for path in points, head:
        ax.plot(*zip(*path), color=WIRE, lw=2.3, solid_capstyle="round")


def draw_image(ax, pixels, x, y, width, height, **style):
    image = ax.imshow(pixels, extent=(x, x + width, y + height, y), aspect="auto", **style)
    box = "round,pad=0,rounding_size=9"
    image.set_clip_path(FancyBboxPatch((x, y), width, height, box, transform=ax.transData))


def draw_photo(ax, photo, x, y, width):
    cell = width / COLS
    row, col = EYE
    corner = x + col * cell, y + row * cell
    draw_image(ax, photo, x, y, width, ROWS * cell)
    for color, lw in (BACKGROUND, 5), (MINT, 2.5):
        ax.add_patch(Rectangle(corner, cell, cell, fill=False, edgecolor=color, lw=lw))


def draw_layers(ax, x, y, scale=1):
    across = scale * np.array([90, 45])
    down = scale * np.array([0, 130])
    for i, (fill, edge) in enumerate(LAYERS):
        corner = np.array([x, y]) + scale * np.array([24 * i - 81, -87.5])
        outline = [corner, corner + across, corner + across + down, corner + down]
        ax.add_patch(Polygon(outline, facecolor=fill, edgecolor=edge, lw=1.6))
        for fraction in np.arange(1, 6) / 6:
            for offset, side in (across, down), (down, across):
                start = corner + fraction * offset
                ax.plot(*zip(start, start + side), color=edge, lw=0.9, alpha=0.68, zorder=1)


def draw_vector(ax, vector, x, y):
    values = vector[:32]
    heights = 52 * values / max(np.abs(values).max(), 1e-12)
    colors = np.where(values >= 0, MINT, BLUE)
    left = x + 5.25 * np.arange(values.size)
    ax.bar(left, -heights, width=3.75, bottom=y, align="edge", color=colors, lw=0)
    ax.plot([x - 2, x + 169], [y, y], color=WIRE, lw=1)


def draw_heatmap(ax, similarity, x, y):
    draw_image(ax, similarity, x, y, 168, 112, cmap="magma", interpolation="nearest")


def draw_caption(ax, lines, x, y, spacing, sizes, align="center"):
    for (text, color), size in zip(lines, sizes):
        weight = "bold" if color == INK else "normal"
        ax.text(x, y, text, color=color, size=size, weight=weight, ha=align, va="center")
        y += spacing


def draw_desktop(photo, vector, similarity):
    ax = canvas(1120, 336)
    draw_arrow(ax, (329, 131), (363, 131))
    draw_arrow(ax, (556, 131), (587, 131), (587, 85), (621, 85))
    draw_arrow(ax, (587, 131), (587, 247), (621, 247))
    draw_photo(ax, photo, 32, 37, width=282)
    draw_layers(ax, 460, 131)
    draw_vector(ax, vector, 642, 85)
    draw_heatmap(ax, similarity, 642, 191)
    draw_caption(ax, PHOTO_TEXT, 173, 261, 30, (24, 19))
    draw_caption(ax, ENCODER_TEXT, 460, 261, 30, (24, 19))
    draw_caption(ax, VECTOR_TEXT, 837, 53, 33, (25, 19, 20), align="left")
    draw_caption(ax, PATCHES_TEXT, 837, 215, 33, (25, 19, 20), align="left")
    return ax.figure


def draw_mobile(photo, vector, similarity):
    ax = canvas(480, 490)
    draw_arrow(ax, (228, 89), (277, 89))
    draw_arrow(ax, (362, 230), (362, 243), (117, 243), (117, 261))
    draw_arrow(ax, (362, 243), (362, 261))
    draw_photo(ax, photo, 20, 24, width=195)
    draw_layers(ax, 362, 89, scale=0.74)
    draw_vector(ax, vector, 33, 330)
    draw_heatmap(ax, similarity, 278, 274)
    draw_caption(ax, PHOTO_TEXT, 117.5, 181, 26, (21, 17))
    draw_caption(ax, ENCODER_TEXT, 362, 181, 26, (21, 17))
    draw_caption(ax, VECTOR_TEXT, 117, 408, 26, (20, 16, 17))
    draw_caption(ax, PATCHES_TEXT, 362, 408, 26, (20, 16, 17))
    return ax.figure


def main():
    with Image.open(ASSETS / "cat.png") as image:
        photo = image.convert("RGB")
    vector, patches = encode(photo)
    similarity = patch_similarity(patches, EYE)
    draw_desktop(photo, vector, similarity).savefig(ASSETS / "encoder.png", dpi=144)
    draw_mobile(photo, vector, similarity).savefig(ASSETS / "encoder-mobile.png", dpi=144)


if __name__ == "__main__":
    main()
