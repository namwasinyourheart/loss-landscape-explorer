"""
Reproduce the classic "Loss Landscape with Optimization Trajectory" illustration
(matplotlib 3D surface + gradient-descent path over it).

Generated figure: outputs/loss_landscape_synthetic.png
"""

import os

import numpy as np

import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUT_PATH = os.path.join(OUT_DIR, "loss_landscape_synthetic.png")

# --- surface definition -----------------------------------------------------
# A convex-ish "bowl" with mild periodic ripples (valleys / peaks bulge out),
# shaped so the minimum sits near (0.5, -0.5, ~-3.5) and the start/peak end of
# the trajectory sits near (-3.5, -4, ~10.5).
CENTER = np.array([0.5, -0.5])
K = 14.0 / 28.25          # curvature so that start distance -> ~10.5
MIN_LOSS = -3.5
RIPPLE_AMP = 0.6
RIPPLE_F = np.array([0.9, 0.7])


def surface(x, y):
    dx, dy = x - CENTER[0], y - CENTER[1]
    bowl = K * (dx**2 + dy**2) + MIN_LOSS
    # ripple vanishes at the center so the true minimum sits exactly at (0.5,-0.5,-3.5)
    ripple = RIPPLE_AMP * np.sin(RIPPLE_F[0] * dx) * np.cos(RIPPLE_F[1] * dy)
    return bowl + ripple


def _num_grad(x, y, eps=1e-4):
    return np.array([
        (surface(x + eps, y) - surface(x - eps, y)) / (2 * eps),
        (surface(x, y + eps) - surface(x, y - eps)) / (2 * eps),
    ])


def trajectory(start, lr=0.15, steps=400, tol=1e-4):
    """Bare-bones gradient descent so the path hugs the slope like real GD."""
    pts = [np.asarray(start, dtype=float)]
    for _ in range(steps):
        g = _num_grad(*pts[-1])
        nxt = pts[-1] - lr * g
        if np.linalg.norm(nxt - pts[-1]) < tol:
            break
        pts.append(nxt)
    a = np.array(pts)
    return a[:, 0], a[:, 1], surface(a[:, 0], a[:, 1])


# --- build figure -----------------------------------------------------------
X, Y = np.meshgrid(np.linspace(-4, 6, 90), np.linspace(-4, 2, 60))
Z = surface(X, Y)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(
    X, Y, Z,
    rstride=2, cstride=2,                 # thin black wireframe mesh edges
    cmap="jet", edgecolor="k", linewidth=0.3,
    antialiased=True,
)
ax.plot_wireframe(X, Y, Z, rstride=2, cstride=2, color="k", linewidth=0.15, alpha=0.35)

# optimization path: dashed white line
tx, ty, tz = trajectory((-3.5, -4.0))
ax.plot(
    tx, ty, tz,
    color="white", linestyle="--", linewidth=2.8, zorder=20, label="Optimization trajectory",
)
# start & end markers (white, thin black rim)
ax.scatter(*([tx[0], ty[0], tz[0]]), s=90, color="white", edgecolors="k", linewidths=1.0,
           depthshade=False, zorder=30)
ax.scatter(*([tx[-1], ty[-1], tz[-1]]), s=90, color="white", edgecolors="k", linewidths=1.0,
           depthshade=False, zorder=30)

# --- cosmetics --------------------------------------------------------------
ax.set_title("Loss Landscape with Optimization Trajectory", fontsize=14, fontweight="bold")
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_zlabel("Loss")

ax.set_xlim(-4, 6)
ax.set_ylim(-4, 2)
ax.set_zlim(-4, 12)
ax.set_zticks([-4, -2, 0, 3, 6, 9, 12])

ax.grid(True, color="0.7", linestyle="-", linewidth=0.5)
for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
    pane.set_pane_color("0.95")
    pane._axinfo["grid"]["color"] = "0.7"

ax.view_init(elev=22, azim=-138)
ax.legend(loc="upper left", frameon=False)

os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print("saved:", OUT_PATH)
plt.show()