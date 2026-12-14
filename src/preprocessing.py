from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


REQUIRED_COLS = [
    "time",
    "acce_x", "acce_y", "acce_z",
    "linacce_x", "linacce_y", "linacce_z",
    "grav_x", "grav_y", "grav_z",
    "gyro_x", "gyro_y", "gyro_z",
    "pos_x", "pos_y",
]

GRAVITY = 9.81
MAX_GAP_S = 0.05
MAX_TILT_DEG = 10.0


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors v (N, 3) by unit quaternions q (N, 4) in (w, x, y, z) order."""
    w, u = q[:, :1], q[:, 1:]
    uv = np.cross(u, v)
    return v + 2.0 * (w * uv + np.cross(u, uv))


def get_ridi_files(ridi_dir: str = "data/ridi") -> list[Path]:
    """Return all sorted RIDI processed/data.csv walk paths."""
    files = sorted(Path(ridi_dir).rglob("processed/data.csv"))
    if not files:
        raise FileNotFoundError(f"No processed/data.csv files found under {ridi_dir}")
    return files


def load_ridi_walk(csv_path: Path | str, ori_prefix: str = "ori") -> dict:
    """
    Load one RIDI walk and rotate IMU signals from phone frame to flat world frame.

    Returns a dict with:
      - walk_name, path, t, dt, fs, duration, total_dist
      - imu_world: (N, 6) -> [linacc_world (3), gyro_world (3)]
      - pos: (N, 2) -> Tango ground-truth [pos_x, pos_y]
      - acc_raw, acc_world: (N, 3) -> raw accel before/after rotation (for plotting)
      - grav_world_mean: (3,) -> world-frame gravity sanity check
      - max_tilt_deg: worst per-sample angle between world-frame gravity and +z
      - max_gap: largest timestamp step (s)
      - gap_idx: indices i where t[i+1] - t[i] > MAX_GAP_S (split walks / drop windows here)
      - has_nan: bool (informational only; rows are not dropped)
    """
    csv_path = Path(csv_path)
    walk_name = csv_path.parent.parent.name
    df = pd.read_csv(csv_path)

    ori_cols = [f"{ori_prefix}_w", f"{ori_prefix}_x", f"{ori_prefix}_y", f"{ori_prefix}_z"]
    cols_to_check = REQUIRED_COLS + ori_cols
    has_nan = bool(df[cols_to_check].isna().any().any())

    t = (df["time"].to_numpy(dtype=np.float64) - df["time"].iloc[0]) / 1e9
    steps = np.diff(t)
    dt = float(np.median(steps))
    fs = 1.0 / dt
    max_gap = float(steps.max())
    gap_idx = np.flatnonzero(steps > MAX_GAP_S)

    acc_raw = df[["acce_x", "acce_y", "acce_z"]].to_numpy(dtype=np.float64)
    linacc_raw = df[["linacce_x", "linacce_y", "linacce_z"]].to_numpy(dtype=np.float64)
    grav_raw = df[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=np.float64)
    gyro_raw = df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(dtype=np.float64)
    pos = df[["pos_x", "pos_y"]].to_numpy(dtype=np.float64)

    ori = df[ori_cols].to_numpy(dtype=np.float64)
    norms = np.linalg.norm(ori, axis=1, keepdims=True)
    ori = ori / np.clip(norms, 1e-12, None)

    acc_world = quat_rotate(ori, acc_raw)
    linacc_world = quat_rotate(ori, linacc_raw)
    gyro_world = quat_rotate(ori, gyro_raw)
    grav_world = quat_rotate(ori, grav_raw)
    grav_world_mean = grav_world.mean(axis=0)
    cos_tilt = grav_world[:, 2] / np.clip(np.linalg.norm(grav_world, axis=1), 1e-12, None)
    max_tilt_deg = float(np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0))).max())

    imu_world = np.hstack([linacc_world, gyro_world])
    total_dist = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())

    return {
        "walk_name": walk_name,
        "path": csv_path,
        "t": t,
        "dt": dt,
        "fs": fs,
        "duration": float(t[-1]),
        "total_dist": total_dist,
        "imu_world": imu_world,
        "pos": pos,
        "acc_raw": acc_raw,
        "acc_world": acc_world,
        "grav_world_mean": grav_world_mean,
        "max_tilt_deg": max_tilt_deg,
        "max_gap": max_gap,
        "gap_idx": gap_idx,
        "has_nan": has_nan,
    }


def plot_alignment_comparison(walk: dict, save_path: str = "plots/04_before_after_alignment.png") -> None:
    """Plot 10s slice of raw phone accel vs. rotated world-frame accel."""
    t = walk["t"]
    t_start = 10.0 if t[-1] > 20.0 else 0.0
    mask = (t >= t_start) & (t <= t_start + 10.0)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    axes[0].plot(t[mask], walk["acc_raw"][mask, 0], label="acce_x (phone)")
    axes[0].plot(t[mask], walk["acc_raw"][mask, 1], label="acce_y (phone)")
    axes[0].plot(t[mask], walk["acc_raw"][mask, 2], label="acce_z (phone)")
    axes[0].set_ylabel("Accel (m/s²)")
    axes[0].set_title(f"Before vs. After Quaternion Rotation — {walk['walk_name']}")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t[mask], walk["acc_world"][mask, 0], label="acc_world_x")
    axes[1].plot(t[mask], walk["acc_world"][mask, 1], label="acc_world_y")
    axes[1].plot(t[mask], walk["acc_world"][mask, 2], label="acc_world_z")
    axes[1].axhline(9.81, color="black", linestyle="--", linewidth=1, alpha=0.6, label="g = 9.81 m/s²")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Accel (m/s²)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def audit_ridi_dataset(ridi_dir: str = "data/ridi") -> None:
    """Validate all RIDI walks for NaNs, sampling rate, and gravity alignment."""
    files = get_ridi_files(ridi_dir)
    print(f"Auditing {len(files)} RIDI walks...\n")

    passed = 0
    flagged = []
    total_time = 0.0
    total_dist = 0.0
    fs_list = []
    first_walk = None

    for idx, path in enumerate(files):
        walk = load_ridi_walk(path)
        if idx == 0:
            first_walk = walk

        gx, gy, gz = walk["grav_world_mean"]
        issues = []
        if walk["has_nan"]:
            issues.append("NaNs present")
        if abs(gz - GRAVITY) > 0.5 or np.hypot(gx, gy) > 0.5:
            issues.append(f"gravity off [{gx:.2f}, {gy:.2f}, {gz:.2f}]")
        if walk["max_tilt_deg"] > MAX_TILT_DEG:
            issues.append(f"max tilt {walk['max_tilt_deg']:.1f} deg")
        if not (180.0 <= walk["fs"] <= 220.0):
            issues.append(f"unusual fs={walk['fs']:.1f} Hz")
        if len(walk["gap_idx"]):
            issues.append(f"{len(walk['gap_idx'])} timestamp gap(s), max {walk['max_gap']:.3f} s")

        if issues:
            flagged.append((walk["walk_name"], "; ".join(issues)))
        else:
            passed += 1

        total_time += walk["duration"]
        total_dist += walk["total_dist"]
        fs_list.append(walk["fs"])

    print(f"Passed all checks : {passed} / {len(files)} walks")
    print(f"Total duration    : {total_time / 60.0:.1f} min ({total_time:.0f} s)")
    print(f"Total distance    : {total_dist / 1000.0:.2f} km ({total_dist:.0f} m)")
    print(f"Sampling rate     : min={min(fs_list):.1f} Hz | median={np.median(fs_list):.1f} Hz | max={max(fs_list):.1f} Hz")

    if flagged:
        print(f"\nFlagged walks ({len(flagged)}):")
        for name, reason in flagged:
            print(f"  - {name}: {reason}")
    else:
        print("\nZero flagged walks — every walk aligned cleanly!")

    if first_walk is not None:
        plot_alignment_comparison(first_walk)
        print("\nSaved plots/04_before_after_alignment.png")


if __name__ == "__main__":
    audit_ridi_dataset()