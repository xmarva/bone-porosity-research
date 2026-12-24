"""Fabric tensor of the bone scan stored in notebooks/bone_scan.nb.

Two estimators on the same data:
  rays  the notebook method: count bone voxels on rays from a centre, fit a quadric (index bounds checked)
  mil   classic mean intercept length: bone length per bone/pore boundary crossing, fit an ellipsoid

Usage: python scripts/bone_tensor.py <task>
  bone        fabric tensor of the scan
  synthetic   both estimators on volumes with a known direction
  stability   effect of the threshold, blur, position and start point
  noise       ratios measured on volumes without a preferred direction
  centres     single-centre rays started in bone and in a pore
  short_axis  stability of the shortest axis
  figure      draw imgs/bone_tensor.png
Needs numpy, scipy and matplotlib.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from make_figures import load_volume, otsu

ROOT = Path(__file__).resolve().parent.parent
AXES = "axis 1, axis 2, axis 3"


def directions(n):
    """n nearly uniform unit vectors on the full sphere (Fibonacci lattice)."""
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    s = np.sqrt(1 - z * z)
    return np.c_[s * np.cos(a), s * np.sin(a), z]


def grid_directions(step):
    """The angular grid of the notebooks: phi in [0, pi), theta in [0, 2 pi)."""
    a = np.radians(step)
    phi, th = np.meshgrid(np.arange(0, np.pi - 1e-9, a), np.arange(0, 2 * np.pi - 1e-9, a), indexing="ij")
    phi, th = phi.ravel(), th.ravel()
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def ray_counts(bone, centres, dirs, radius=None):
    """Mean number of bone voxels on rays from the centres; voxels outside the volume are skipped."""
    shape = np.array(bone.shape)
    steps = np.arange(1, (radius or max(shape)) + 1)
    out = np.zeros(len(dirs))
    for i, d in enumerate(dirs):
        p = np.rint(steps[:, None] * d).astype(int)[None] + np.asarray(centres)[:, None]
        ok = ((p >= 0) & (p < shape)).all(-1)
        q = np.where(ok[..., None], p, 0)
        out[i] = (bone[q[..., 0], q[..., 1], q[..., 2]] & ok).sum() / len(centres)
    return out


def quadratic(v):
    x, y, z = v.T
    return np.c_[x * x, y * y, z * z, 2 * x * y, 2 * y * z, 2 * x * z]


def to_matrix(c):
    return np.array([[c[0], c[3], c[5]], [c[3], c[1], c[4]], [c[5], c[4], c[2]]])


def rays_tensor(counts, dirs):
    """Notebook fit: x'Tx + g'x = 1 through the points count * direction."""
    p = counts[:, None] * dirs
    c = np.linalg.lstsq(np.c_[quadratic(p), p], np.ones(len(p)), rcond=None)[0]
    return to_matrix(c)


def mil_values(grey, level, dirs, points=40000, h=1.0, ball=None, centre=None, seed=0):
    """Bone intercept length per direction, from boundary crossings of short test segments."""
    rng = np.random.default_rng(seed)
    centre = (np.array(grey.shape) - 1) / 2 if centre is None else np.asarray(centre, float)
    ball = ball or min(grey.shape) / 2 - 2
    p = rng.normal(size=(points, 3))
    p *= (ball * rng.random(points) ** (1 / 3) / np.linalg.norm(p, axis=1))[:, None]
    p += centre
    get = lambda q: map_coordinates(grey, q.T, order=1, mode="nearest") > level
    out = np.empty(len(dirs))
    for i, d in enumerate(dirs):
        a, b = get(p - 0.5 * h * d), get(p + 0.5 * h * d)
        out[i] = (a.mean() + b.mean()) * h / (a != b).mean()  # 2 * bone fraction / crossings per length
    return out


def mil_tensor(mil, dirs):
    return to_matrix(np.linalg.lstsq(quadratic(dirs), mil**-2.0, rcond=None)[0])


def axes_of(tensor):
    """Semi-axes (long to short) and their directions for the ellipsoid x'Tx = 1."""
    w, v = np.linalg.eigh(tensor)
    v = v * np.where(v[np.abs(v).argmax(0), range(3)] < 0, -1, 1)
    return np.where(w > 0, np.abs(w) ** -0.5, np.nan), v.T


def describe(name, tensor):
    r, v = axes_of(tensor)
    print(f"{name:<44} semi-axes {np.round(r, 2)}  long/short {r[0] / r[2]:.2f}  long axis {np.round(v[0], 2)}")
    return r, v


def inner_centres(shape, radius, n, seed=1):
    return np.random.default_rng(seed).integers(radius, np.array(shape) - radius, size=(n, 3))


def compare(grey, level, tag, n=300):
    bone, d = grey > level, directions(n)
    mid = [np.array(grey.shape) // 2]
    describe(f"{tag}: rays, one centre, 15 deg grid", rays_tensor(ray_counts(bone, mid, g := grid_directions(15), 49), g))
    describe(f"{tag}: rays, mean of 3000 centres", rays_tensor(ray_counts(bone, inner_centres(grey.shape, 25, 3000), d, 25), d))
    return describe(f"{tag}: MIL", mil_tensor(mil_values(grey, level, d), d))


def synthetic():
    print("Stretched random fields. The true ratio is known from the blur width.")
    for sigma in [(3, 3, 3), (3, 3, 4.5), (3, 3, 6)]:
        f = gaussian_filter(np.random.default_rng(5).normal(size=(140, 140, 140)), sigma)[20:120, 20:120, 20:120]
        compare(f, np.median(f), f"true {sigma[2] / 3:.2f}", n=200)


def load_bone():
    """The scan cropped to its central 100 x 100 x 100 cube, and the bone/pore threshold."""
    v = load_volume(ROOT / "notebooks" / "bone_scan.nb")
    return v[:, :, 14:114].astype(float), otsu(v)


def bone():
    v, t = load_bone()
    print(f"bone cube {v.shape}, threshold {t:.0f}, bone fraction {(v > t).mean():.3f}")
    r, a = compare(v, t, "bone")
    d = directions(300)
    m = mil_values(v, t, d)
    T = mil_tensor(m, d)
    fit = np.einsum("ij,jk,ik->i", d, T, d) ** -0.5
    w, q = np.linalg.eigh(T)
    H = q @ np.diag(w**-0.5) @ q.T
    print("MIL range over directions", m.min().round(2), m.max().round(2), "| fit error, rms %.1f%%" % (100 * np.sqrt(np.mean((fit / m - 1) ** 2))))
    print("fabric tensor, trace 1 (" + AXES + "):\n", (H / np.trace(H)).round(4))
    for i in range(3): print(f"  axis {i + 1}: MIL {r[i]:.2f} voxels, direction {a[i].round(3)}")


def stability():
    v, t = load_bone(); d = directions(150)
    base = axes_of(mil_tensor(mil_values(v, t, d), d))[1][0]
    ang = lambda u: np.degrees(np.arccos(min(1, abs(u @ base))))
    def line(name, T):
        r, u = axes_of(T); print(f"{name:<34} long/short {r[0] / r[2]:.2f}  mid/short {r[1] / r[2]:.2f}  long axis {u[0].round(2)}  turned {ang(u[0]):.0f} deg"); return r[0] / r[2]
    print("MIL, threshold")
    for dt in (-200, -100, 0, 100, 200): line(f"  {t + dt:.0f}, bone fraction {(v > t + dt).mean():.2f}", mil_tensor(mil_values(v, t + dt, d), d))
    print("MIL, smoothing and segment length")
    for s in (0.7, 1.5): line(f"  blur {s}", mil_tensor(mil_values(gaussian_filter(v, s), t, d), d))
    for h in (0.5, 2.0): line(f"  segment {h}", mil_tensor(mil_values(v, t, d, h=h), d))
    print("MIL, eight sub-balls of radius 23")
    k = [line(f"  centre {c}", mil_tensor(mil_values(v, t, d, ball=23, centre=c, points=20000), d)) for c in np.array(np.meshgrid(*[[26, 73]] * 3)).reshape(3, -1).T]
    print("  long/short: mean %.2f, sd %.2f" % (np.mean(k), np.std(k, ddof=1)))
    print("Rays, single centre moved around")
    b, g = v > t, grid_directions(15); rs = []
    for c in inner_centres(v.shape, 35, 200):
        r, u = axes_of(rays_tensor(ray_counts(b, [c], g, 35), g)); rs.append([r[0] / r[2], ang(u[0])])
    rs = np.array(rs); good = np.isfinite(rs[:, 0])
    print("  valid ellipsoids %d of 200 | long/short: 10%% %.2f, median %.2f, 90%% %.2f | angle to the MIL axis: median %.0f deg (random axes: 60)" % (good.sum(), *np.percentile(rs[good, 0], [10, 50, 90]), np.median(rs[good, 1])))


def noise():
    """How large long/short gets for volumes with no preferred direction, at the pore size of the bone."""
    d, big, small = directions(150), [], []
    for s in range(16):
        f = gaussian_filter(np.random.default_rng(100 + s).normal(size=(120,) * 3), 1.95)[10:110, 10:110, 10:110]
        m = mil_values(f, np.quantile(f, 0.525), d)
        r, _ = axes_of(mil_tensor(m, d)); big.append([r[0] / r[2], m.mean()])
        r, _ = axes_of(mil_tensor(mil_values(f, np.quantile(f, 0.525), d, ball=23, centre=(26, 26, 26), points=20000), d)); small.append(r[0] / r[2])
    big = np.array(big)
    print("isotropic fields, mean MIL %.1f voxels" % big[:, 1].mean())
    print("  whole cube: long/short mean %.3f, max %.3f of 16" % (big[:, 0].mean(), big[:, 0].max()))
    print("  sub-balls:  long/short mean %.3f, max %.3f of 16" % (np.mean(small), np.max(small)))


def centres():
    """Single-centre rays on a field stretched 2:1 along axis 3: does the start point decide the answer?"""
    f = gaussian_filter(np.random.default_rng(5).normal(size=(140,) * 3), (3, 3, 6))[20:120, 20:120, 20:120]
    b, g = f > np.median(f), grid_directions(15)
    for name, inside in (("bone", True), ("pore", False)):
        c = [q for q in inner_centres(b.shape, 35, 400, seed=3) if b[tuple(q)] == inside][:150]
        a = [np.degrees(np.arccos(min(1, abs(axes_of(rays_tensor(ray_counts(b, [q], g, 35), g))[1][0][2])))) for q in c]
        print(f"  start in {name}: {len(c)} centres, long axis within 30 deg of the true one in {100 * np.mean(np.array(a) < 30):.0f}% (chance: 13%), median angle {np.median(a):.0f} deg")


def short_axis():
    v, t = load_bone(); d = directions(150)
    get = lambda *a, **k: axes_of(mil_tensor(mil_values(*a, d, **k), d))[1][2]
    base = get(v, t); ang = lambda u: round(float(np.degrees(np.arccos(min(1, abs(u @ base))))))
    print("short axis", base.round(2), "| turn with threshold -200..+200:", [ang(get(v, t + q)) for q in (-200, -100, 100, 200)],
          "| blur 0.7, 1.5:", [ang(get(gaussian_filter(v, s), t)) for s in (0.7, 1.5)])
    print("turn in eight sub-balls:", [ang(get(v, t, ball=23, centre=c, points=20000)) for c in np.array(np.meshgrid(*[[26, 73]] * 3)).reshape(3, -1).T])


def long_short(tensor):
    r, _ = axes_of(tensor)
    return r[0] / r[2]


def stretched_ratios(k):
    """Ratios measured by both methods on a random field stretched k times along axis 3."""
    f = gaussian_filter(np.random.default_rng(5).normal(size=(140,) * 3), (3, 3, 3 * k))[20:120, 20:120, 20:120]
    d, m = directions(200), np.median(f)
    rays = rays_tensor(ray_counts(f > m, inner_centres(f.shape, 25, 3000), d, 25), d)
    return long_short(rays), long_short(mil_tensor(mil_values(f, m, d), d))


def isotropic_ratio(seed):
    f = gaussian_filter(np.random.default_rng(100 + seed).normal(size=(120,) * 3), 1.95)[10:110, 10:110, 10:110]
    return long_short(mil_tensor(mil_values(f, np.quantile(f, 0.525), directions(150)), directions(150)))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    INK, SOFT, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.titlesize": 11, "axes.titlelocation": "left"})
    d = directions(200)
    truth = [1, 1.25, 1.5, 1.75, 2]
    with ProcessPoolExecutor(6) as pool:
        pairs, flat = pool.map(stretched_ratios, truth), pool.map(isotropic_ratio, range(16))
        (rays, mil), flat = zip(*pairs), list(flat)
    v, t = load_bone(); m = mil_values(v, t, d); Tn = mil_tensor(m, d); r, u = axes_of(Tn); bone_ratio = r[0] / r[2]

    fig = plt.figure(figsize=(14, 4.7), facecolor="white")
    a = fig.add_axes([0.045, 0.13, 0.26, 0.76])
    a.plot([1, 2], [1, 2], color=SOFT, lw=1.5, ls=(0, (6, 4)), label="exact answer", zorder=1)
    for y, c, n in ((mil, BLUE, "mean intercept length"), (rays, ORANGE, "voxel count on rays (notebooks)")):
        a.plot(truth, y, color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=n, zorder=3)
    a.annotate(f"{mil[-1]:.2f}", (2, mil[-1]), xytext=(8, -4), textcoords="offset points"); a.annotate(f"{rays[-1]:.2f}", (2, rays[-1]), xytext=(8, -4), textcoords="offset points")
    a.set(xlabel="true long/short ratio of a synthetic volume", ylabel="measured long/short ratio", xlim=(0.95, 2.14), ylim=(0.9, 2.1)); a.set_title("Only MIL recovers a known direction", pad=12)
    a.legend(frameon=False, loc="upper left", fontsize=9)

    b = fig.add_axes([0.325, 0.05, 0.31, 0.83], projection="3d")
    ph, th = np.meshgrid(np.linspace(0, np.pi, 90), np.linspace(0, 2 * np.pi, 180))
    n = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], -1)
    R = np.einsum("...i,ij,...j->...", n, Tn, n) ** -0.5
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]); norm = Normalize(r[2], r[0])
    b.plot_surface(*(n * R[..., None]).transpose(2, 0, 1), facecolors=cmap(norm(R)), rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False, alpha=0.92)
    for q, w in zip(r, u):
        e = np.array([-1, 1])[:, None] * w * 13.2
        for s in (0, 1): b.plot(*np.stack([w * (q if s else -q), e[s]]).T, color=INK, lw=1.5)
        far = e[1] if e[1] @ np.array([0.7, -0.62, 0.35]) > 0 else e[0]
        b.text(*(far * 1.13), f"{q:.1f}", ha="center", va="center")
    b.set(xlim=(-11, 11), ylim=(-11, 11), zlim=(-11, 11)); b.set_box_aspect((1, 1, 1), zoom=0.98); b.view_init(20, -42)
    for x, l in ((b.xaxis, "axis 1"), (b.yaxis, "axis 2"), (b.zaxis, "axis 3")):
        x.set_label_text(l, fontsize=9); x.set_ticks([-10, 0, 10]); x.pane.set_facecolor("white"); x.pane.set_edgecolor(GRID); x._axinfo["grid"]["color"] = GRID; x.set_tick_params(labelsize=8)
    fig.text(0.345, 0.921, "Bone: MIL ellipsoid, true proportions, in voxels", fontsize=11)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=fig.add_axes([0.665, 0.28, 0.008, 0.42])); cb.outline.set_visible(False); cb.set_label("MIL, voxels")

    c = fig.add_axes([0.80, 0.13, 0.18, 0.76])
    jit = np.random.default_rng(0).uniform(-0.13, 0.13, len(flat))
    c.scatter(flat, 0.35 + jit, s=64, color="#9c9c9c", ec="white", lw=1.5); c.scatter([bone_ratio], [1], s=110, color=BLUE, ec="white", lw=1.5, zorder=3)
    c.annotate(f"{bone_ratio:.2f}", (bone_ratio, 1), xytext=(0, 11), textcoords="offset points", ha="center")
    c.set_yticks([0.35, 1], ["16 volumes\nwithout\ndirection", "bone"]); c.tick_params(axis="y", length=0, labelcolor=INK)
    c.set(xlim=(1.0, 1.125), ylim=(0, 1.3), xticks=[1, 1.04, 1.08, 1.12], xlabel="long/short ratio, MIL"); c.set_title("Weak in bone, but above noise", pad=12)
    for x in (a, c):
        x.grid(axis="both" if x is a else "x", color=GRID, lw=0.8); x.set_axisbelow(True); x.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(ROOT / "imgs" / "bone_tensor.png", dpi=130)
    print("rays", np.round(rays, 2), "mil", np.round(mil, 2), "| noise max %.3f | bone %.3f" % (max(flat), bone_ratio))


if __name__ == "__main__":
    {"synthetic": synthetic, "bone": bone, "stability": stability, "noise": noise, "centres": centres, "short_axis": short_axis, "figure": figure}[sys.argv[1]]()
