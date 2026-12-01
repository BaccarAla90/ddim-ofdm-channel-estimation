import numpy as np
import matplotlib.pyplot as plt

np.random.seed(7)

# 1. Floorplan: list of wall segments [x1, y1, x2, y2] in a 10m x 10m map
walls = np.array([
    [0.0, 0.0, 10.0, 0.0], [10.0, 0.0, 10.0, 10.0],   # Outer boundary
    [10.0, 10.0, 0.0, 10.0], [0.0, 10.0, 0.0, 0.0],
    [3.5, 0.0, 3.5, 6.5],                              # Left corridor wall
    [6.5, 3.5, 6.5, 10.0],                             # Right corridor wall
    [6.5, 6.5, 8.5, 6.5],                              # Asymmetric room divider
])
A, B = walls[:, :2], walls[:, 2:]
E = B - A  # Wall direction vectors, shape (W, 2)

# LiDAR configuration: 12 beams spanning 360 degrees
num_rays = 12
ray_angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
max_range, sigma_lidar = 8.0, 0.25


def raycast(poses):
    """Vectorized 2D ray-segment intersection for K poses -> (K, num_rays) distances."""
    angles = poses[:, 2:3] + ray_angles[None, :]            # (K, R)
    Dx, Dy = np.cos(angles), np.sin(angles)                 # Ray directions
    Ox, Oy = poses[:, 0:1], poses[:, 1:2]                   # Ray origins

    # Solve O + t*D = A + u*E via 2D cross products, broadcast to (K, R, W)
    denom = Dx[:, :, None] * E[None, None, :, 1] - Dy[:, :, None] * E[None, None, :, 0]
    AOx = A[None, None, :, 0] - Ox[:, :, None]
    AOy = A[None, None, :, 1] - Oy[:, :, None]

    with np.errstate(divide="ignore", invalid="ignore"):
        t = (AOx * E[None, None, :, 1] - AOy * E[None, None, :, 0]) / denom
        u = (AOx * Dy[:, :, None] - AOy * Dx[:, :, None]) / denom

    hit = (np.abs(denom) > 1e-9) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    t_valid = np.where(hit, t, max_range)
    return np.minimum(np.min(t_valid, axis=2), max_range)


# 2. Control sequence (v, omega) to drive the robot through all 3 rooms
controls = (
    [(0.30, 0.0)] * 22 + [(0.05, -np.pi / 10)] * 5 +
    [(0.30, 0.0)] * 10 + [(0.05, -np.pi / 10)] * 5 +
    [(0.30, 0.0)] * 20 + [(0.05,  np.pi / 10)] * 5 +
    [(0.30, 0.0)] * 10
)
T = len(controls)

# Generate ground-truth trajectory and noisy LiDAR scans
true_poses = np.zeros((T + 1, 3))
true_poses[0] = [1.8, 1.5, np.pi / 2]
scans = np.zeros((T, num_rays))

for t, (v, w) in enumerate(controls):
    x, y, th = true_poses[t]
    true_poses[t + 1] = [x + v * np.cos(th), y + v * np.sin(th), (th + w) % (2 * np.pi)]
    true_scan = raycast(true_poses[t + 1 : t + 2])[0]
    scans[t] = np.clip(true_scan + np.random.normal(0, sigma_lidar, num_rays), 0.0, max_range)

# 3. Initialize N=600 particles uniformly across the entire map (global localization)
N = 600
particles = np.column_stack([
    np.random.uniform(0.2, 9.8, N),
    np.random.uniform(0.2, 9.8, N),
    np.random.uniform(0, 2 * np.pi, N),
])
weights = np.ones(N) / N
est_poses = np.zeros((T, 2))
snapshots = {}

# 4. Monte Carlo Localization Loop
for t, (v, w) in enumerate(controls):
    # (a) PREDICT: apply noisy odometry motion model
    v_noisy = v + np.random.normal(0, 0.05, N)
    w_noisy = w + np.random.normal(0, 0.04, N)
    particles[:, 0] = np.clip(particles[:, 0] + v_noisy * np.cos(particles[:, 2]), 0.05, 9.95)
    particles[:, 1] = np.clip(particles[:, 1] + v_noisy * np.sin(particles[:, 2]), 0.05, 9.95)
    particles[:, 2] = (particles[:, 2] + w_noisy) % (2 * np.pi)

    # (b) UPDATE: compare each particle's simulated LiDAR scan to the real scan
    pred_scans = raycast(particles)
    log_lik = -0.5 * np.sum(((scans[t] - pred_scans) / sigma_lidar) ** 2, axis=1)
    log_w = np.log(weights + 1e-300) + log_lik
    weights = np.exp(log_w - np.max(log_w))
    weights /= np.sum(weights)

    est_poses[t] = np.sum(particles[:, :2] * weights[:, None], axis=0)
    if t in (0, 12, T - 1):
        snapshots[t] = particles[:, :2].copy()

    # (c) RESAMPLE when effective sample size drops
    if 1.0 / np.sum(weights ** 2) < N / 2:
        idx = np.random.choice(N, size=N, replace=True, p=weights)
        particles = particles[idx]
        weights.fill(1.0 / N)

# 5. Plot floorplan, convergence snapshots, and final LiDAR rays
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, step in zip(axes, [0, 12, T - 1]):
    for x1, y1, x2, y2 in walls:
        ax.plot([x1, x2], [y1, y2], "k-", lw=2)
    pts = snapshots[step]
    ax.scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.4, c="tab:orange", label="Particles")
    ax.plot(true_poses[: step + 2, 0], true_poses[: step + 2, 1], "b-", lw=1.5, label="True path")
    ax.scatter(*true_poses[step + 1, :2], c="blue", s=50, zorder=5)
    if step == T - 1:
        ax.plot(est_poses[15:, 0], est_poses[15:, 1], "r--", lw=1.5, label="MCL estimate")
        # Draw final LiDAR beams from the true robot pose
        rx, ry, rth = true_poses[-1]
        for ang, dist in zip(rth + ray_angles, scans[-1]):
            ax.plot([rx, rx + dist * np.cos(ang)], [ry, ry + dist * np.sin(ang)], "g-", alpha=0.3)
    ax.set_title(f"Step {step + 1}")
    ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.3, 10.3); ax.set_aspect("equal")

axes[-1].legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()