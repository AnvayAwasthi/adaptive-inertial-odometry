import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

try:
    from src.preprocessing import DEFAULT_ORI_PREFIX, get_ridi_files, load_ridi_walk, quat_conj, quat_multiply, quat_yaw
    from src.windowing import EVAL_STRIDE, WINDOW_SIZE, create_or_load_splits, get_placement, slice_walk_windows
    from src.metrics import REPO_ROOT, evaluate_walk, save_benchmark, summarize_results
except ModuleNotFoundError:
    from preprocessing import DEFAULT_ORI_PREFIX, get_ridi_files, load_ridi_walk, quat_conj, quat_multiply, quat_yaw
    from windowing import EVAL_STRIDE, WINDOW_SIZE, create_or_load_splits, get_placement, slice_walk_windows
    from metrics import REPO_ROOT, evaluate_walk, save_benchmark, summarize_results


RIDI_DIR = REPO_ROOT / "data" / "ridi"
SPLITS_PATH = REPO_ROOT / "data" / "splits.json"
PLOTS_DIR = REPO_ROOT / "plots"

STEP_LOWPASS_HZ = 3.0
STEP_MIN_INTERVAL_S = 0.3
PROMINENCE_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
HEADING_INIT_DIST_M = 2.0


def load_split(split: str, ori_prefix: str = DEFAULT_ORI_PREFIX, stride: int = EVAL_STRIDE) -> list[dict]:
    """Load a split with its windows and segments."""
    files = get_ridi_files(str(RIDI_DIR))
    splits = create_or_load_splits(files, splits_path=str(SPLITS_PATH))
    path_by_name = {p.parent.parent.name: p for p in files}

    walks = []
    for name in splits[split]:
        walk = load_ridi_walk(path_by_name[name], ori_prefix=ori_prefix)
        _, y, starts, seg, _ = slice_walk_windows(walk, stride=stride)
        if len(y) == 0:
            continue
        walk["placement"] = get_placement(name)
        walk["y_true"] = y.astype(np.float64)
        walk["starts"] = starts
        walk["segment_ids"] = seg
        walk["segment_pos_init"] = [walk["pos"][starts[seg == s][0]] for s in range(seg.max() + 1)]
        walks.append(walk)
    return walks


def _segment_ranges(walk: dict):
    starts, seg = walk["starts"], walk["segment_ids"]
    for s in range(seg.max() + 1):
        mask = seg == s
        yield mask, int(starts[mask][0]), int(starts[mask][-1]) + WINDOW_SIZE


def predict_zero(walk: dict) -> np.ndarray:
    return np.zeros_like(walk["y_true"])


def predict_double_integration(walk: dict) -> np.ndarray:
    """Double integrate horizontal acceleration, restarting from rest in each segment."""
    acc_xy, t, starts = walk["imu_world"][:, :2], walk["t"], walk["starts"]
    y = np.zeros_like(walk["y_true"])
    for mask, lo, hi in _segment_ranges(walk):
        dt = np.diff(t[lo:hi + 1], prepend=t[lo])[:, None]
        vel = np.cumsum(acc_xy[lo:hi + 1] * dt, axis=0)
        pos = np.cumsum(vel * dt, axis=0)
        bounds = np.append(starts[mask], hi) - lo
        y[mask] = np.diff(pos[bounds], axis=0)
    return y


def _vertical_acc_filtered(walk: dict) -> np.ndarray:
    if "_az_filtered" not in walk:
        b, a = butter(2, STEP_LOWPASS_HZ / (walk["fs"] / 2.0))
        walk["_az_filtered"] = filtfilt(b, a, walk["imu_world"][:, 2])
    return walk["_az_filtered"]


def detect_steps(walk: dict, prominence: float) -> np.ndarray:
    """Step peaks in low passed vertical acceleration."""
    peaks, _ = find_peaks(
        _vertical_acc_filtered(walk),
        prominence=prominence,
        distance=max(1, int(STEP_MIN_INTERVAL_S * walk["fs"])),
    )
    return peaks


def _steps_per_window(peaks: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.searchsorted(peaks, starts + WINDOW_SIZE) - np.searchsorted(peaks, starts)


def pdr_heading(walk: dict) -> np.ndarray:
    """Start direction from the first 2 m of ground truth, then how far the phone has turned since. Gyro z integration drifted too much on leg walks."""
    pos, q = walk["pos"], walk["ori_world"]
    heading = np.zeros(len(pos))
    for _, lo, hi in _segment_ranges(walk):
        moved = np.linalg.norm(pos[lo:hi + 1] - pos[lo], axis=1)
        far = np.flatnonzero(moved >= HEADING_INIT_DIST_M)
        d = pos[lo + far[0]] - pos[lo] if len(far) else np.array([1.0, 0.0])
        turned = quat_yaw(quat_multiply(q[lo:hi + 1], quat_conj(q[lo])))
        heading[lo:hi + 1] = np.arctan2(d[1], d[0]) + turned
    return heading


def predict_pdr(walk: dict, step_len_m: float, prominence: float, **_) -> np.ndarray:
    peaks = detect_steps(walk, prominence)
    heading = pdr_heading(walk)
    cos_cum = np.concatenate([[0.0], np.cumsum(np.cos(heading[peaks]))])
    sin_cum = np.concatenate([[0.0], np.cumsum(np.sin(heading[peaks]))])
    starts = walk["starts"]
    i0 = np.searchsorted(peaks, starts)
    i1 = np.searchsorted(peaks, starts + WINDOW_SIZE)
    return step_len_m * np.stack([cos_cum[i1] - cos_cum[i0], sin_cum[i1] - sin_cum[i0]], axis=1)


def fit_pdr(train_walks: list[dict]) -> dict:
    """Pick step length and peak prominence on train walks only."""
    true_dist = np.concatenate([np.linalg.norm(w["y_true"], axis=1) for w in train_walks])
    best = None
    for prom in PROMINENCE_GRID:
        counts = np.concatenate([_steps_per_window(detect_steps(w, prom), w["starts"]) for w in train_walks])
        if counts.sum() == 0:
            continue
        step_len = float(true_dist.sum() / counts.sum())
        err = float(np.mean(np.abs(counts * step_len - true_dist)))
        if best is None or err < best["train_window_dist_err_m"]:
            best = {"prominence": prom, "step_len_m": round(step_len, 4), "train_window_dist_err_m": round(err, 4)}
    if best is None:
        raise RuntimeError("No steps detected on train walks for any prominence")
    return best


def run_baselines(split: str = "test", ori_prefix: str = DEFAULT_ORI_PREFIX, save: bool = True, plot: bool = True) -> dict:
    if split not in ("val", "test"):
        raise ValueError("Baselines are scored on 'val' or 'test' only")

    train_walks = load_split("train", ori_prefix)
    eval_walks = load_split(split, ori_prefix)

    mean_step = np.concatenate([w["y_true"] for w in train_walks]).mean(axis=0)
    pdr_params = fit_pdr(train_walks)
    predictors = {
        "zero": (predict_zero, None),
        "train_mean": (lambda w: np.tile(mean_step, (len(w["y_true"]), 1)), {"mean_step_m": mean_step.round(4).tolist()}),
        "double_integration": (predict_double_integration, None),
        "pdr": (lambda w: predict_pdr(w, **pdr_params), pdr_params),
    }

    summaries, per_walk = {}, {}
    for name, (predict, fitted) in predictors.items():
        walk_metrics = evaluate_predictor(predict, eval_walks)
        summary = summarize_results(walk_metrics)
        summary.update({"split": split, "ori_prefix": ori_prefix, "fitted_on_train": fitted})
        summaries[name], per_walk[name] = summary, walk_metrics
        if save:
            save_benchmark(f"{name}_{ori_prefix}_{split}", summary)

    print_table(summaries, f"Baselines on {split} ({len(eval_walks)} walks, ori_prefix='{ori_prefix}')")
    print(f"PDR fitted on train: step length {pdr_params['step_len_m']} m, peak prominence {pdr_params['prominence']} m/s²")
    if plot:
        plot_paths(per_walk, pick_by="pdr",
                   styles={"double_integration": ("tab:orange", "--"), "pdr": ("tab:green", "-")},
                   title=f"Baselines vs. truth, typical {split} walk per placement ({ori_prefix})",
                   out_name=f"05_baselines_{split}_{ori_prefix}.png")
    return summaries


def evaluate_predictor(predict, walks: list[dict]) -> list[dict]:
    """Score predict(walk) -> (n_windows, 2) on every walk."""
    walk_metrics = []
    for w in walks:
        m = evaluate_walk(w["y_true"], predict(w), segment_ids=w["segment_ids"], segment_pos_init=w["segment_pos_init"])
        m["walk_name"], m["placement"] = w["walk_name"], w["placement"]
        walk_metrics.append(m)
    return walk_metrics


def print_table(summaries: dict, title: str) -> None:
    cols = [("WinErr", "per_window_err_m"), ("WinMed", "per_window_err_median_m"), ("ATE", "ate_m"),
            ("RTE10m", "rte_10m_m"), ("RTE60s", "rte_60s_m"), ("Final", "final_err_m"), ("Drift%", "drift_pct")]
    print(f"\n=== {title}, metres unless % ===")
    print(f"{'Method':20s}" + "".join(f"{c:>9s}" for c, _ in cols))
    for name, s in summaries.items():
        print(f"{name:20s}" + "".join(f"{s[k]:9.2f}" for _, k in cols))


def plot_paths(per_walk: dict, pick_by: str, styles: dict, title: str, out_name: str) -> None:
    """True vs predicted paths for the median ATE walk (by pick_by) of each placement."""
    by_place = {}
    for m in per_walk[pick_by]:
        by_place.setdefault(m["placement"], []).append(m)
    picks = []
    for place in sorted(by_place)[:4]:
        ms = sorted(by_place[place], key=lambda m: m["ate_m"])
        picks.append(ms[len(ms) // 2]["walk_name"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    for ax, walk_name in zip(axes.flat, picks):
        lookup = {name: next(m for m in ms if m["walk_name"] == walk_name) for name, ms in per_walk.items()}
        for k, path in enumerate(lookup[pick_by]["paths_true"]):
            ax.plot(path[:, 0], path[:, 1], color="black", lw=2, label="True (Tango)" if k == 0 else None)
        for name, (color, ls) in styles.items():
            for k, path in enumerate(lookup[name]["paths_pred"]):
                label = f"{name} (ATE {lookup[name]['ate_m']:.1f} m)" if k == 0 else None
                ax.plot(path[:, 0], path[:, 1], color=color, ls=ls, lw=1.5, label=label)
        start = lookup[pick_by]["paths_true"][0][0]
        ax.scatter(*start, color="black", s=50, zorder=5)
        ax.set_title(f"{walk_name} ({lookup[pick_by]['placement']})", fontsize=11)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / out_name
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    split_arg = sys.argv[1] if len(sys.argv) > 1 else "test"
    for prefix in ("rv", "ori"):
        run_baselines(split_arg, prefix)
