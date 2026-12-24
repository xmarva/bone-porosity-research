"""Draw the README figures from the bone scan stored inside notebooks/bone_scan.nb.

Usage: python scripts/make_figures.py [output folder, default: imgs]
Needs numpy, scipy and matplotlib.
"""
import base64
import re
import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parent.parent
BONE, PORE = "#c8553d", "#b9c0c7"


def load_volume(notebook):
    """Decode the first CompressedData block of the notebook: a packed array of doubles."""
    text = notebook.read_text(encoding="latin-1")
    start = text.index('CompressedData["') + len('CompressedData["')
    packed = re.sub(r"\\?\s", "", text[start : text.index('"', start)])
    raw = zlib.decompress(base64.b64decode(packed.removeprefix("1:")))
    assert raw[:5] == b"!boRe", "unexpected data format"
    rank = int.from_bytes(raw[5:9], "little")
    shape = np.frombuffer(raw, "<i4", rank, 9)
    return np.frombuffer(raw, "<f8", -1, 9 + 4 * rank).reshape(shape)


def otsu(volume):
    """Threshold that best separates two brightness classes."""
    counts, edges = np.histogram(volume, 256)
    centres = (edges[1:] + edges[:-1]) / 2
    below = counts.cumsum()[:-1]
    above = counts.sum() - below
    total = (counts * centres).cumsum()
    mean_below = total[:-1] / below
    mean_above = (total[-1] - total[:-1]) / above
    return centres[np.argmax(below * above * (mean_below - mean_above) ** 2)]


def render(volume, level, size=620, azimuth=35, elevation=28):
    """Orthographic ray casting of the surface volume == level, with simple shading."""
    solid = np.pad(gaussian_filter(volume, 0.7), 2, constant_values=volume.min())
    az, el = np.radians([azimuth, elevation])
    camera = np.array([-np.sin(el), np.cos(el) * np.cos(az), np.cos(el) * np.sin(az)])
    view = -camera
    right = np.cross([-1, 0, 0], camera)  # axis 0 points down in the picture
    right /= np.linalg.norm(right)
    down = -np.cross(camera, right)
    half = np.linalg.norm(solid.shape) / 2
    u = np.linspace(-half, half, size)
    origin = (np.array(solid.shape) - 1) / 2 + u[:, None, None] * down + u[None, :, None] * right - half * view
    depth = np.full((size, size), np.nan)
    for t in np.arange(0, 2 * half, 0.6):
        todo = np.isnan(depth)
        points = origin[todo] + t * view
        hit = map_coordinates(solid, points.T, order=1, cval=volume.min()) > level
        depth[todo] = np.where(hit, t, np.nan)
    seen = ~np.isnan(depth)
    points = (origin[seen] + depth[seen][:, None] * view).T
    normal = -np.stack([map_coordinates(g, points, order=1) for g in np.gradient(gaussian_filter(solid, 0.8))])
    normal /= np.linalg.norm(normal, axis=0) + 1e-9
    light = np.array([-0.80, 0.55, 0.22])
    diffuse = np.clip(light / np.linalg.norm(light) @ normal, 0, 1)
    crowding = gaussian_filter((solid > level).astype(float), 3)  # darkens the inside of the pores
    open_sky = 1 - np.clip(map_coordinates(crowding, points + 3 * normal, order=1), 0, 0.8)
    image = np.ones((size, size, 4))
    image[..., 3] = 0
    colour = np.array([0.96, 0.90, 0.80])
    image[seen, :3] = np.clip(colour * ((0.35 + 0.80 * diffuse) * open_sky**0.9 * 1.25)[:, None], 0, 1)
    image[seen, 3] = 1
    rows, cols = np.where(seen)
    return image[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]


def figure_scan(volume, level, path):
    fig = plt.figure(figsize=(12, 5.4), facecolor="white")
    grid = fig.add_gridspec(2, 4, width_ratios=[1.15, 1.15, 1, 1], wspace=0.08, hspace=0.16)
    ax = fig.add_subplot(grid[:, :2])
    ax.imshow(render(volume, level))
    ax.set_title("Bone sample, 100 × 100 × 128 voxels")
    ax.axis("off")
    look = dict(cmap="gray", vmin=np.percentile(volume, 1), vmax=np.percentile(volume, 99.5))
    slices = [("Slice, axis 1", volume[50]), ("Slice, axis 2", volume[:, 50]), ("Slice, axis 3", volume[:, :, 64])]
    for cell, (title, data) in zip([grid[0, 2], grid[0, 3], grid[1, 2]], slices):
        ax = fig.add_subplot(cell)
        ax.imshow(data, **look)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(grid[1, 3])
    ax.imshow(volume[50] > level, cmap="gray")
    ax.set_title("Axis 1, bone in white", fontsize=10)
    ax.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_method(volume, level, path, step=15):
    bone = volume[50, :, 14:114] > level  # central slice, cropped to a square
    centre = np.array(bone.shape) // 2
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2), facecolor="white")
    left.imshow(np.where(bone[..., None], to_rgb("#f3ead9"), to_rgb("#6f7780")))
    ends = []
    for angle in np.radians(np.arange(0, 360, step)):
        direction = np.array([-np.sin(angle), np.cos(angle)])
        points = np.rint(centre + np.arange(1, max(bone.shape))[:, None] * direction).astype(int)
        points = points[((points >= 0) & (points < bone.shape)).all(axis=1)]
        inside = bone[points[:, 0], points[:, 1]]
        left.scatter(points[~inside, 1], points[~inside, 0], s=2, color="#a9b1b8")
        left.scatter(points[inside, 1], points[inside, 0], s=6, color=BONE)
        ends.append(inside.sum() * np.array([np.cos(angle), np.sin(angle)]))
    left.legend(
        handles=[Patch(color="#f3ead9", label="bone"), Patch(color="#6f7780", label="pore"),
                 Line2D([], [], marker="o", ls="", color=BONE, label="counted voxel")],
        loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False,
    )
    left.set_title("1. Count bone voxels along each ray")
    left.axis("off")
    ends = np.array(ends)
    for x, y in ends:
        right.plot([0, x], [0, y], color=PORE, lw=1)
    right.scatter(*ends.T, color=BONE, zorder=3)
    right.set_title("2. Place a point at that distance")
    right.set_xlabel("bone voxels")
    right.set_aspect("equal")
    right.grid(alpha=0.25)
    right.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "imgs"
    out.mkdir(parents=True, exist_ok=True)
    scan = load_volume(ROOT / "notebooks" / "bone_scan.nb")
    threshold = otsu(scan)
    figure_scan(scan, threshold, out / "bone_scan.png")
    figure_method(scan, threshold, out / "ray_method.png")
    print(f"scan {scan.shape}, threshold {threshold:.0f}, figures saved to {out}")
