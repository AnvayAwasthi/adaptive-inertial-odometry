from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

csv_files = sorted(Path("data/ridi").rglob("processed/data.csv"))
print(f"Total RIDI walks found: {len(csv_files)}")
if not csv_files:
    raise SystemExit("No processed/data.csv files under data/ridi — run this from the project root.")
sample_path = csv_files[0]
walk_name = sample_path.parent.parent.name
print(f"Inspecting: {sample_path}")
df = pd.read_csv(sample_path)

t = (df["time"].to_numpy() - df["time"].iloc[0]) / 1e9
dt = np.median(np.diff(t))
fs = 1.0 / dt

acc = df[["acce_x", "acce_y", "acce_z"]].to_numpy()
gyro = df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy()
pos = df[["pos_x", "pos_y"]].to_numpy()

total_dist = np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()

print(f"Rows: {len(df)} | Duration: {t[-1]:.2f} s | Sampling rate: {fs:.2f} Hz")

Path("plots").mkdir(exist_ok=True)

t_start = 10.0 if t[-1] > 20.0 else 0.0
mask = (t >= t_start) & (t <= t_start + 10.0)

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

axes[0].plot(t[mask], acc[mask, 0], label="acce_x")
axes[0].plot(t[mask], acc[mask, 1], label="acce_y")
axes[0].plot(t[mask], acc[mask, 2], label="acce_z")
axes[0].set_ylabel("Accel (m/s²)")
axes[0].set_title(f"Raw IMU Waveforms (10s slice) — {walk_name}")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

axes[1].plot(t[mask], gyro[mask, 0], label="gyro_x")
axes[1].plot(t[mask], gyro[mask, 1], label="gyro_y")
axes[1].plot(t[mask], gyro[mask, 2], label="gyro_z")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Gyro (rad/s)")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("plots/01_raw_imu.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 6))
plt.plot(pos[:, 0], pos[:, 1], linewidth=2, label="True Path (Tango)")
plt.scatter(pos[0, 0], pos[0, 1], color="green", s=80, zorder=5, label="Start")
plt.scatter(pos[-1, 0], pos[-1, 1], color="red", s=80, marker="X", zorder=5, label="End")
plt.xlabel("X (meters)")
plt.ylabel("Y (meters)")
plt.title(f"2D Ground-Truth Path ({total_dist:.1f} m) — {walk_name}")
plt.axis("equal")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("plots/02_ground_truth_path.png", dpi=150)
plt.close()


def quat_rotate(q, v):
    """Rotate vectors v (N,3) by unit quaternions q (N,4) in (w, x, y, z) order."""
    w, u = q[:, :1], q[:, 1:]
    uv = np.cross(u, v)
    return v + 2.0 * (w * uv + np.cross(u, uv))


# Assumes the walker is at rest at t=0 (v0 = 0).
# Naive dead reckoning: rotate gravity-free acceleration into the world frame
# using the Tango orientation, then double-integrate in the horizontal plane.
linacc = df[["linacce_x", "linacce_y", "linacce_z"]].to_numpy()
ori = df[["ori_w", "ori_x", "ori_y", "ori_z"]].to_numpy()
ori /= np.linalg.norm(ori, axis=1, keepdims=True)

# Sanity check on rotation direction: device-frame gravity rotated into the
# world frame should land on the Z axis (about +9.8 or -9.8 m/s^2, depending on the
# dataset's sign convention) with X/Y near zero.
grav = df[["grav_x", "grav_y", "grav_z"]].to_numpy()
g_world = quat_rotate(ori, grav).mean(axis=0)
print(f"Gravity in world frame (mean): [{g_world[0]:.2f}, {g_world[1]:.2f}, {g_world[2]:.2f}]")
if abs(abs(g_world[2]) - 9.81) > 0.5 or np.hypot(g_world[0], g_world[1]) > 0.5:
    raise SystemExit("Rotation check failed: quaternion may be inverted (try conjugating it).")

a_xy = quat_rotate(ori, linacc)[:, :2]

dts = np.diff(t, prepend=t[0])[:, None]
v = np.cumsum(a_xy * dts, axis=0)
p_pred = pos[0] + np.cumsum(v * dts, axis=0)

errors = np.linalg.norm(p_pred - pos, axis=1)
ate = np.sqrt(np.mean(errors**2))  # RMSE over every timestep
final_err = errors[-1]
print(f"Naive dead reckoning over {total_dist:.1f} m walked: "
      f"ATE (RMSE) = {ate:.1f} m | final error = {final_err:.1f} m")

plt.figure(figsize=(6, 6))
plt.plot(pos[:, 0], pos[:, 1], linewidth=2, label="True Path (Tango)")
plt.plot(p_pred[:, 0], p_pred[:, 1], linewidth=1.5, linestyle="--", label="Double Integration")
plt.scatter(pos[0, 0], pos[0, 1], color="green", s=80, zorder=5, label="Start")
plt.scatter(pos[-1, 0], pos[-1, 1], color="red", s=80, marker="X", zorder=5, label="True End")
plt.scatter(p_pred[-1, 0], p_pred[-1, 1], color="orange", s=80, marker="X", zorder=5, label="Predicted End")
plt.xlabel("X (meters)")
plt.ylabel("Y (meters)")
plt.title(f"Naive Dead Reckoning (ATE {ate:.1f} m) — {walk_name}")
plt.axis("equal")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("plots/03_dead_reckoning.png", dpi=150)
plt.close()