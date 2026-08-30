"""
Experiment: a HARD loss surface demonstrating the characteristic features of
neural loss landscapes, with automatic detection & classification of the
topological features:

  * global minimum (deep / sharp basin)
  * local minima (several basins)
  * saddle points (passes separating basins)
  * sharp (large curvature) vs flat (small curvature) minima
  * low-frequency roughness (typical of over-parameterized models)
  * linear mode connectivity / loss barrier between two minima

Outputs (saved under outputs/):
  features_3d_surface.png        - classic jet 3D surface with features annotated
  features_2d_contour.png        - 2D contour with critical points + GD paths
  features_mode_connectivity.png - 1D loss along line min-A <-> min-B, barrier
"""

import os

import numpy as np

import matplotlib.pyplot as plt

# a "hard" analytic loss: broad bowl + sharp basin + flat basin + shallow basin + ripple
A_CENTER = np.array([2.4,  2.4])   # sharp, deep   (steep, small curvature radius)
B_CENTER = np.array([-2.4, 1.8])   # flat, deep    (wide, small curvature)
C_CENTER = np.array([-0.2, -2.6])  # shallow local

def loss(x, y):
    bowl = 0.03 * (x * x + y * y)
    sharp_a = -2.6 * np.exp(-2.0 * ((x - A_CENTER[0]) ** 2 + (y - A_CENTER[1]) ** 2))
    flat_b  = -2.6 * np.exp(-0.20 * ((x - B_CENTER[0]) ** 2 + (y - B_CENTER[1]) ** 2))
    shallow_c = -1.6 * np.exp(-1.0 * ((x - C_CENTER[0]) ** 2 + (y - C_CENTER[1]) ** 2))
    rough = 0.35 * np.sin(1.6 * x) * np.cos(1.5 * y)
    return bowl + sharp_a + flat_b + shallow_c + rough


# --- numerical machinery ----------------------------------------------------
def _grad(x, y, eps=1e-4):
    return np.array([
        (loss(x + eps, y) - loss(x - eps, y)) / (2 * eps),
        (loss(x, y + eps) - loss(x, y - eps)) / (2 * eps),
    ])


def _hess(x, y, eps=1e-4):
    h = np.zeros((2, 2))
    for i, ax in enumerate([x, y]):
        p, m = np.array([x, y], dtype=float), np.array([x, y], dtype=float)
        p[i] += eps
        m[i] -= eps
        h[:, i] = (_grad(*p) - _grad(*m)) / (2 * eps)
    return h


def find_critical_points(xg, yg, tol=1e-6, dedup=0.5):
    """Newton refinement of gradient zeros, classified by Hessian eigenvalues."""
    fx, fy = xg[0], yg[:, 0]
    gx, gy = np.meshgrid(fx, fy)
    G = np.stack([_grad(x, y) for x, y in zip(gx.ravel(), gy.ravel())]).reshape(*gx.shape, 2)
    gn = np.linalg.norm(G, axis=-1)

    seeds = []
    for i in range(1, gn.shape[0] - 1):
        for j in range(1, gn.shape[1] - 1):
            patch = gn[i - 1:i + 2, j - 1:j + 2]
            if patch.min() == gn[i, j] and gn[i, j] < 0.6:
                seeds.append((fx[j], fy[i]))

    crits = []
    for sx, sy in seeds:
        p = np.array([sx, sy])
        for _ in range(60):
            g, H = _grad(*p), _hess(*p)
            try:
                step = np.linalg.solve(H + 1e-9 * np.eye(2), -g)
            except np.linalg.LinAlgError:
                break
            p = p + step
            if np.linalg.norm(step) < tol:
                break
        h = _hess(*p)
        if np.linalg.norm(_grad(*p)) > 0.5 or not np.all(np.isfinite(h)):
            continue
        evals = np.sort(np.linalg.eigvalsh(h))
        kind = "max" if evals[0] < 0 and evals[1] < 0 else \
               "saddle" if evals[0] < 0 < evals[1] else "min"
        if all(np.linalg.norm(p - q) > dedup for (q, *_ ) in crits):
            crits.append((p, kind, float(loss(*p)), evals))
    return crits


def gradient_descent(x0, y0, lr=0.08, steps=400, tol=1e-6):
    p = np.array([x0, y0], dtype=float)
    path = [p.copy()]
    for _ in range(steps):
        p = p - lr * _grad(*p)
        if np.linalg.norm(p - path[-1]) < tol:
            break
        path.append(p.copy())
    a = np.array(path)
    return a[:, 0], a[:, 1], loss(a[:, 0], a[:, 1])


# --- build grid --------------------------------------------------------------
X, Y = np.meshgrid(np.linspace(-6, 6, 140), np.linspace(-6, 6, 120))
Z = loss(X, Y)

crits = find_critical_points(X, Y)
mins = [(p, e, v) for p, k, v, e in crits if k == "min"]
saddles = [(p, e, v) for p, k, v, e in crits if k == "saddle"]
maxes = [(p, e, v) for p, k, v, e in crits if k == "max"]
print(f"critical points: {len(mins)} minima, {len(saddles)} saddles, {len(maxes)} maxima")
for i, (p, e, v) in enumerate(mins):
    sharpness = float(np.sqrt(e[0] * e[1]))  # geometric mean curvature
    print(f"  min[{i}] at ({p[0]:+.2f},{p[1]:+.2f})  loss={v:+.2f}  curvature(mean)={sharpness:.2f}")
for (p, e, v) in saddles:
    print(f"  saddle ({p[0]:+.2f},{p[1]:+.2f})  loss={v:+.2f}")

if not mins:
    raise SystemExit("no minima detected -- tune the loss / tolerance")

# global = deepest basin; local = deepest of the remaining ones
global_min = min(mins, key=lambda m: m[2])
local_min = min((m for m in mins if m is not global_min), key=lambda m: m[2])

# clip for display so the ripple/walls do not flatten the colors
def clip(z, p=98):
    hi = np.percentile(z, p)
    return np.where(z > hi, hi, z)

# --- figure 1: 3D surface -----------------------------------------------------
fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, clip(Z), rstride=2, cstride=2, cmap="jet",
                edgecolor="k", linewidth=0.25, antialiased=True)
for p, _, _ in mins:
    ax.scatter(*p, zs=loss(*p), s=90, color="black", depthshade=False)
for (p, e, v), c, lab in [(global_min, "red", "Global min"), (local_min, "orange", "Local min")]:
    ax.scatter(*p, zs=v, s=40, color=c, depthshade=False, label=lab)
    ax.text(*p, v + 0.3, lab, color=c, fontweight="bold", fontsize=9)
for p, _, _ in saddles:
    ax.scatter(*p, zs=loss(*p), s=90, marker="*", color="lime", depthshade=False)
    ax.text(*p, loss(*p) + 0.3, "Saddle", color="lime", fontsize=9)
a, b = global_min[0], local_min[0]
ax.plot([a[0], b[0]], [a[1], b[1]], [loss(*a), loss(*b)], color="white",
        linestyle="--", linewidth=2, label="Connectivity (barrier)")
ax.set_title("Hard Loss Landscape — Topological Features", fontsize=13, fontweight="bold")
ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_zlabel("Loss")
ax.legend(loc="upper left", frameon=False, fontsize=8)
ax.view_init(elev=22, azim=-135)
os.makedirs("outputs", exist_ok=True)
fig.savefig("outputs/features_3d_surface.png", dpi=150, bbox_inches="tight")


# --- figure 2: 2D contour + GD paths -------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8))
cf = ax.contourf(X, Y, clip(Z), levels=40, cmap="jet")
ax.contour(X, Y, clip(Z), levels=20, colors="k", linewidths=0.3, alpha=0.4)

# gradient-descent trajectories from random starts, colored by arrival basin
rng = np.random.RandomState(7)
for _ in range(14):
    x0, y0 = rng.uniform(-5, 5), rng.uniform(-5, 5)
    tx, ty, tz = gradient_descent(x0, y0)
    dest = min(mins, key=lambda m: np.linalg.norm(m[0] - [tx[-1], ty[-1]]))
    ax.plot(tx, ty, color="white", linewidth=1.6)
    ax.scatter(tx[0], ty[0], s=30, color="white", edgecolors="k", zorder=5)

for (p, _, _), c, lab in [(global_min, "red", "Global min"), (local_min, "orange", "Local min")]:
    ax.scatter(*p, s=90, color=c, edgecolors="k", zorder=6, label=lab)
N = len(mins)
for (p, _, _) in mins:
    if p is not global_min[0] and p is not local_min[0]:
        ax.scatter(*p, s=70, color="yellow", edgecolors="k", zorder=6)
for (p, _, _) in saddles:
    ax.scatter(*p, s=110, marker="*", color="lime", edgecolors="k", zorder=6, label="Saddle")

# connectivity line with barrier
js = np.linspace(0, 1, 80)
lx, ly = a[0] + js * (b[0] - a[0]), a[1] + js * (b[1] - a[1])
ax.plot(lx, ly, color="magenta", linestyle="--", linewidth=2, label="Connectivity path")
ax.set_title("2D Map — basins, saddles, GD trajectories & barrier path", fontsize=12, fontweight="bold")
ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
ax.legend(loc="lower center", frameon=False, fontsize=8, ncol=3)
cbar = fig.colorbar(cf, ax=ax, shrink=0.85)
cbar.set_label("Loss (clipped)")
fig.savefig("outputs/features_2d_contour.png", dpi=150, bbox_inches="tight")


# --- figure 3: mode connectivity / loss barrier --------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
zline = loss(lx, ly)
# linear interpolation between the two endpoint losses (the "no barrier" baseline)
zlin = loss(*a) + js * (loss(*b) - loss(*a))
barrier = float(np.max(zline - zlin))
ax.plot(js, zline, color="purple", linewidth=2.5, label="Loss along path A→B")
ax.plot(js, zlin, color="gray", linestyle="--", linewidth=2, label="Linear interpolation")
ax.fill_between(js, zlin, zline, where=zline > zlin, color="magenta", alpha=0.25)
ax.scatter([0, 1], [loss(*a), loss(*b)], s=70, color="red", zorder=5)
ax.annotate("Loss barrier\n= %.3f" % barrier, xy=(js[np.argmax(zline - zlin)], np.max(zline)),
            xytext=(0.35, np.max(zline) * 0.55),
            arrowprops=dict(arrowstyle="->", color="k"), fontsize=11)
ax.set_title("Linear Mode Connectivity: A ≡ Global min  →  B ≡ Local min", fontsize=12, fontweight="bold")
ax.set_xlabel("interpolation t ∈ [0,1] (A → B)"); ax.set_ylabel("Loss")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.3)
fig.savefig("outputs/features_mode_connectivity.png", dpi=150, bbox_inches="tight")

for f in ["features_3d_surface.png", "features_2d_contour.png", "features_mode_connectivity.png"]:
    print("saved: outputs/" + f)
print(f"loss barrier (mode connectivity) between A,B = {barrier:.3f}")