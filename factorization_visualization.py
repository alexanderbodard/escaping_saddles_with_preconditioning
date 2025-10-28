import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# Set seed for reproducibility
np.random.seed(0)

# Generate symmetric rank-1 matrix Y = u u^T
u = np.random.randn(2)
Y = np.outer(u, u)

# Objective function
def f(w):
    W = np.outer(w, w)
    return 0.5 * np.linalg.norm(W - Y, 'fro')**2

# Gradient of f at w
def grad_f(w):
    W = np.outer(w, w)
    return 2 * (W - Y) @ w

# Standard gradient descent
lr = 0.001
w_gd = 10 * np.random.randn(2)
trajectory_gd = [w_gd.copy()]
for _ in range(1000):
    w_gd -= lr * grad_f(w_gd)
    trajectory_gd.append(w_gd.copy())
trajectory_gd = np.array(trajectory_gd)

# Custom arcsinh-scaled gradient method
lr = 0.1
barL = 1.0
w_arc = trajectory_gd[0].copy()  # start from same initial point
trajectory_arc = [w_arc.copy()]
for _ in range(1000):
    grad = grad_f(w_arc)
    norm_grad = np.linalg.norm(grad)
    if norm_grad > 1e-12:
        scale = np.arcsinh(barL * norm_grad) / norm_grad
        w_arc -= lr * scale * grad
    trajectory_arc.append(w_arc.copy())
trajectory_arc = np.array(trajectory_arc)

# Grid for contour plots
def compute_contour_data(xlim, ylim, f, res=200):
    x_vals = np.linspace(*xlim, res)
    y_vals = np.linspace(*ylim, res)
    X, Y_ = np.meshgrid(x_vals, y_vals)
    Z = np.array([[f(np.array([x, y])) for x in x_vals] for y in y_vals])
    return X, Y_, Z

# Outer plot limits
outer_xlim = (-10, 25)
outer_ylim = (-10, 25)

# Inner zoomed-in limits
inner_xlim = (-3, 3)
inner_ylim = (-3, 3)

# Compute outer contour
X_out, Y_out, Z_out = compute_contour_data(outer_xlim, outer_ylim, f, res = 500)

# Create main figure and axes
fig, ax = plt.subplots(figsize=(16, 5))
contours = ax.contour(X_out, Y_out, Z_out, levels=100, cmap='viridis')
ax.plot(trajectory_gd[:, 0], trajectory_gd[:, 1], 'r.-', label='GD')
ax.plot(trajectory_arc[:, 0], trajectory_arc[:, 1], 'b.-', label='P-GD')
ax.plot([u[0], -u[0]], [u[1], -u[1]], 'ko', label='Ground truth ±u')
ax.set_xlim(outer_xlim)
ax.set_ylim(outer_ylim)
# ax.set_title("Symmetric Matrix Factorization")
ax.set_xlabel("x", fontsize=18)
ax.set_ylabel("y", fontsize=18)
# ax.legend()
ax.grid(True)

plt.tick_params(axis='both', which='major', labelsize=14)
plt.tick_params(axis='both', which='minor', labelsize=14)

# Add zoomed-in inset
axins = inset_axes(ax, width="40%", height="40%", loc="center right")
X_in, Y_in, Z_in = compute_contour_data(inner_xlim, inner_ylim, f)
axins.contour(X_in, Y_in, Z_in, levels=50, cmap='viridis')
axins.plot(trajectory_gd[:, 0], trajectory_gd[:, 1], 'r.-')
axins.plot(trajectory_arc[:, 0], trajectory_arc[:, 1], 'b.-')
axins.plot([u[0], -u[0]], [u[1], -u[1]], 'ko')
axins.set_xlim(inner_xlim)
axins.set_ylim(inner_ylim)
axins.set_xticks([])
axins.set_yticks([])

plt.tick_params(axis='both', which='major', labelsize=14)
plt.tick_params(axis='both', which='minor', labelsize=14)

# Connect inset to main plot
mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="gray", lw=1)

plt.tight_layout()

plt.savefig("figures/factorization_visualization.pdf")

plt.show()