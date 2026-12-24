"""Porosity, strut thickness, pore size and conduction of the bone scan stored in notebooks/bone_scan.nb.

Thickness is the local thickness: every point gets the diameter of the largest ball that contains it
and fits inside the phase. Conduction is the effective conductivity of the bone network along one axis,
as a share of a solid block: pores do not conduct, the side walls are insulated.

Usage: python scripts/bone_structure.py <task>
  check    both measurements on shapes with a known answer and on a finer grid
  bone     the sample at five thresholds between bone and pores
  parts    conduction in eight parts of the sample
  noise    conduction of random volumes without a preferred direction (a few minutes)
  figure   draw imgs/bone_structure.png (a few minutes)
Needs numpy, scipy and matplotlib.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, generate_binary_structure, label, zoom
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from bone_tensor import ROOT, load_bone

SHIFTS = (-200, -100, 0, 100, 200)
WORKERS = 6


def surface_points(grey, level):
    """Points where the grid lines cross the surface grey == level, found by linear interpolation."""
    points = []
    for axis in range(3):
        g = np.moveaxis(grey, axis, 0)
        a, b = g[:-1], g[1:]
        cut = np.nonzero((a > level) != (b > level))
        p = np.array(cut, float)
        p[0] += (level - a[cut]) / (b[cut] - a[cut])
        points.append(np.insert(p[1:], axis, p[0], axis=0).T)
    return np.concatenate(points)


def local_thickness(grey, level, bone=True, step=0.25):
    """Local thickness, in voxels, of every voxel of the phase. Ball centres lie on a grid of half voxels."""
    surface = cKDTree(surface_points(grey, level))
    fine = zoom(grey, [2 * n - 1 for n in grey.shape] / np.array(grey.shape), order=1)
    centres = np.argwhere((fine > level) == bone) / 2
    radius = surface.query(centres)[0]
    todo = np.argwhere((grey > level) == bone).astype(float)
    result = []
    for low in np.arange(np.floor(radius.max() / step) * step, -step / 2, -step):
        ring = (radius >= low) & (radius < low + step)
        if not ring.any() or not len(todo):
            continue
        r = radius[ring].mean()
        inside = np.isfinite(cKDTree(centres[ring]).query(todo, distance_upper_bound=r)[0])
        result.append(np.full(inside.sum(), 2 * r))
        todo = todo[~inside]
    return np.concatenate(result + [np.zeros(len(todo))])


def conduction(solid, axis):
    """Effective conductivity along an axis; 1 for a solid block. Returns the value and the flux mismatch."""
    m = np.moveaxis(solid, axis, 0)
    parts = label(m)[0]
    through = np.intersect1d(parts[0], parts[-1])
    m = np.isin(parts, through[through > 0])
    n = m.sum()
    if n == 0:
        return 0.0, 0.0
    index = np.full(m.shape, -1)
    index[m] = np.arange(n)
    pairs = []
    for a in range(3):
        i = np.moveaxis(index, a, 0)
        both = (i[:-1] >= 0) & (i[1:] >= 0)
        pairs.append([i[:-1][both], i[1:][both]])
    i, j = np.concatenate(pairs, axis=1)
    links = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
    links = links + links.T
    diagonal = np.asarray(links.sum(1)).ravel()
    first, last = index[0][m[0]], index[-1][m[-1]]
    diagonal[first] += 2  # the two outer faces, half a voxel away, are held at 1 and 0
    diagonal[last] += 2
    source = np.zeros(n)
    source[first] = 2
    start = 1 - (np.nonzero(m)[0] + 0.5) / len(m)
    x, failed = cg(diags(diagonal) - links, source, x0=start, rtol=1e-5, maxiter=5000, M=diags(1 / diagonal))
    assert not failed, "the solver did not converge"
    flow_in, flow_out = (2 * (1 - x[first])).sum(), (2 * x[last]).sum()
    return flow_in * len(m) / m[0].size, abs(flow_in / flow_out - 1)


def largest_share(phase, corners):
    """Share of the phase that belongs to its largest connected part."""
    parts = label(phase, generate_binary_structure(3, 3 if corners else 1))[0]
    return np.bincount(parts.ravel())[1:].max() / phase.sum()


def distances(n=60):
    """Coordinates of an n-cube, measured from a point that is not on the grid."""
    return np.stack(np.indices((n, n, n)), -1) - n / 2 - np.array([0.13, 0.37, 0.21])


def check():
    print("Local thickness, voxels")
    p = distances()
    tilted = np.array([1, 2, 3]) / 14**0.5
    for size in (4, 6, 8, 10):
        shapes = {
            "plate": np.abs(p[..., 0]),
            "tilted plate": np.abs(p @ tilted),
            "rod": np.linalg.norm(p[..., :2], axis=-1),
            "tilted rod": np.linalg.norm(p - (p @ tilted)[..., None] * tilted, axis=-1),
            "ball": np.linalg.norm(p, axis=-1),
        }
        found = {k: local_thickness(-d, -size / 2).mean() for k, d in shapes.items()}
        print(f"  true {size:>2}: " + ", ".join(f"{k} {x:.2f}" for k, x in found.items()))
    print("Conduction")
    p = distances(41) + np.array([0.13, 0.37, 0.21]) + 0.5
    block, layers = np.ones((40, 40, 40), bool), np.zeros((40, 40, 40), bool)
    layers[:, ::4] = layers[:, 1::4] = True
    print(f"  solid block, exact 1: {conduction(block, 0)[0]:.4f}")
    print(f"  layers with half of the volume, exact 0.5 along and 0 across: {conduction(layers, 0)[0]:.4f}, {conduction(layers, 1)[0]:.4f}")
    for radius in (10, 14):
        solid = np.linalg.norm(p, axis=-1) > radius
        f = 1 - solid.mean()
        print(f"  block with a round pore of {f:.3f} of the volume, Maxwell's formula {(1 - f) / (1 + f / 2):.4f}: {conduction(solid, 0)[0]:.4f}")
    grey, level = load_bone()
    grey = grey[25:75, 25:75, 25:75]
    fine = zoom(grey, 2, order=1, grid_mode=True, mode="nearest")
    for name, g in (("scan grid", grey), ("grid twice as fine", fine)):
        f = flows(g > level)
        print(f"  middle of the sample, {name}: axes 1-3 {f.round(3)}, largest/smallest {spread(f):.3f}")


def measure(shift):
    """All numbers of the sample at one threshold."""
    grey, level = load_bone()
    level += shift
    solid = grey > level
    flow = [conduction(solid, a) for a in range(3)]
    return {
        "level": level,
        "porosity": 1 - solid.mean(),
        "strut": local_thickness(grey, level).mean(),
        "pore": local_thickness(grey, level, bone=False).mean(),
        "bone_share": largest_share(solid, True),
        "pore_share": largest_share(~solid, False),
        "flow": np.array([f[0] for f in flow]),
        "mismatch": max(f[1] for f in flow),
    }


def sweep():
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(measure, SHIFTS))


def bone():
    for r in sweep():
        print(f"threshold {r['level']:.0f}: porosity {r['porosity']:.3f}, struts {r['strut']:.2f}, pores {r['pore']:.2f} voxels, "
              f"largest part of bone {r['bone_share']:.4f}, of pores {r['pore_share']:.4f}")
        print(f"  conduction along axes 1-3: {r['flow'].round(4)}, largest/smallest {spread(r['flow']):.3f}, flux mismatch {r['mismatch']:.0e}")


def flows(solid):
    return np.array([conduction(solid, a)[0] for a in range(3)])


def isotropic(job):
    """Conduction along the axes of a random volume with a given porosity and no preferred direction."""
    seed, porosity, size = job
    field = gaussian_filter(np.random.default_rng(100 + seed).normal(size=(size + 20,) * 3), 1.95)[10:-10, 10:-10, 10:-10]
    return flows(field > np.quantile(field, porosity))


def spread(flow):
    return flow.max(-1) / flow.min(-1)


def random_spread(porosities, volumes=16, size=100):
    """Largest / smallest conduction over the axes, one row per porosity and one column per random volume."""
    jobs = [(s, p, size) for p in porosities for s in range(volumes)]
    with ProcessPoolExecutor(WORKERS) as pool:
        return spread(np.array(list(pool.map(isotropic, jobs)))).reshape(len(porosities), volumes)


def noise():
    grey, level = load_bone()
    porosities = [(grey <= level + shift).mean() for shift in SHIFTS[::2]]
    for p, r in zip(porosities, random_spread(porosities)):
        print(f"random volumes, porosity {p:.2f}: largest/smallest conduction mean {r.mean():.3f}, max {r.max():.3f} of {len(r)}")


def parts():
    grey, level = load_bone()
    solid = grey > level
    for corner in np.ndindex(2, 2, 2):
        part = solid[tuple(slice(50 * c, 50 * c + 50) for c in corner)]
        f = flows(part)
        print(f"part {corner}: porosity {1 - part.mean():.2f}, conduction {f.round(3)}, best along axis {f.argmax() + 1}, largest/smallest {spread(f):.2f}")
    r = random_spread([1 - solid.mean()], 32, 50)
    print(f"random volumes of the same size: largest/smallest mean {r.mean():.2f}, max {r.max():.2f} of {r.size}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, bone_colour, pore_colour, grey_bar = "#191919", "#666666", "#e6e6e6", "#c8553d", "#257de0", "#b4b4b4"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft,
                         "axes.edgecolor": grid, "axes.titlesize": 11, "axes.titlelocation": "left"})
    volume, _ = load_bone()
    rows = sweep()
    level = np.array([r["level"] for r in rows])
    random = random_spread([r["porosity"] for r in rows[::2]])

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.4), facecolor="white")
    fig.subplots_adjust(left=0.03, right=0.985, bottom=0.13, top=0.88, wspace=0.17)

    a.hist(volume.ravel(), 60, color=grey_bar, edgecolor="white", linewidth=0.6)
    top = a.get_ylim()[1]
    for r in rows[::2]:
        main = r is rows[2]
        a.plot([r["level"]] * 2, [0, top * 1.06], color=ink, lw=2 if main else 1.2, ls="-" if main else (0, (4, 3)))
        a.text(r["level"], top * 1.09, f"{100 * r['porosity']:.0f}%", ha="center", weight="bold" if main else "normal")
    a.text(level[0] - 110, top * 1.09, "pores:", ha="right", color=soft)
    a.set(ylim=(0, top * 1.18), yticks=[], xlabel="grey level; everything left of a line counts as pores")
    a.set_title("One broad peak: the threshold is a choice", pad=10)

    for key, colour, name in (("pore", pore_colour, "pore size"), ("strut", bone_colour, "strut thickness")):
        y = np.array([r[key] for r in rows])
        b.plot(level, y, color=colour, lw=2, marker="o", ms=8, mec="white", mew=2, clip_on=False)
        for i in (0, 2, 4):
            above = (key == "pore") == (i > 0)
            b.annotate(f"{y[i]:.1f}", (level[i], y[i]), xytext=(0, 9 if above else -17), textcoords="offset points", ha="center")
        b.text(level[3], y[3] + (0.75 if key == "pore" else -0.95), name, ha="right" if key == "pore" else "center", color=ink)
    b.set(ylim=(0, 11.5), xticks=level.round(), xlabel="threshold, grey level")
    b.set_title("Mean sizes, voxels", pad=10)

    jitter = np.random.default_rng(0).uniform(-36, -12, random.shape)  # left of the bone points
    c.scatter(level[::2, None] + jitter, random, s=42, color=grey_bar, ec="white", lw=1, label="16 random volumes without direction")
    y = np.array([spread(r["flow"]) for r in rows])
    c.plot(level, y, color=bone_colour, lw=2, marker="o", ms=9, mec="white", mew=2, label="bone, best along axis 3", zorder=3)
    for i in (0, 2, 4):
        c.annotate(f"{y[i]:.2f}", (level[i], y[i]), xytext=(-3, 9), textcoords="offset points", ha="right" if i == 2 else "center")
    c.set(ylim=(0.99, max(y.max(), random.max()) + 0.07), xticks=level.round(), xlabel="threshold, grey level")
    c.set_title("Conduction, best axis / worst axis", pad=10)
    c.legend(frameon=False, loc="upper left", fontsize=9)

    for x in (a, b, c):
        x.spines[["top", "right", "left"]].set_visible(False)
        x.tick_params(length=0)
        x.set_axisbelow(True)
    for x in (b, c):
        x.grid(axis="y", color=grid, lw=0.8)
    fig.savefig(ROOT / "imgs" / "bone_structure.png", dpi=130)


if __name__ == "__main__":
    {"check": check, "bone": bone, "noise": noise, "parts": parts, "figure": figure}[sys.argv[1]]()
