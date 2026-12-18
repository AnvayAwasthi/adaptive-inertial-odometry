import json
from collections import defaultdict
from pathlib import Path
import numpy as np

try:
    from src.windowing import reconstruct_trajectory
except ModuleNotFoundError:
    from windowing import reconstruct_trajectory


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "results" / "benchmarks.json"
RTE_DIST_M = 10.0
RTE_TIME_STEPS = 60

METRIC_KEYS = (
    "per_window_err_m",
    "per_window_err_median_m",
    "ate_m",
    "rte_10m_m",
    "rte_60s_m",
    "final_err_m",
    "drift_pct",
)


def per_window_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(y_pred) - np.asarray(y_true), axis=1)


def _rmse(sq_errors: list[np.ndarray]) -> float:
    sq = np.concatenate(sq_errors) if sq_errors else np.empty(0)
    return float(np.sqrt(sq.mean())) if len(sq) else float("nan")


def ate_sq_errors(p_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    return np.sum((p_pred - p_true) ** 2, axis=1)


def rte_distance_sq_errors(p_true: np.ndarray, p_pred: np.ndarray, dist_m: float = RTE_DIST_M) -> np.ndarray:
    seg_lens = np.linalg.norm(np.diff(p_true, axis=0), axis=1)
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_lens)])
    j = np.searchsorted(cum_dist, cum_dist + dist_m, side="left")
    i = np.flatnonzero(j < len(p_true))
    j = j[i]
    return np.sum(((p_pred[j] - p_pred[i]) - (p_true[j] - p_true[i])) ** 2, axis=1)


def rte_time_sq_errors(p_true: np.ndarray, p_pred: np.ndarray, n_steps: int = RTE_TIME_STEPS) -> np.ndarray:
    if len(p_true) <= n_steps:
        return np.empty(0)
    d_true = p_true[n_steps:] - p_true[:-n_steps]
    d_pred = p_pred[n_steps:] - p_pred[:-n_steps]
    return np.sum((d_pred - d_true) ** 2, axis=1)


def compute_ate(p_true: np.ndarray, p_pred: np.ndarray) -> float:
    """RMSE of the position error along the path."""
    return _rmse([ate_sq_errors(p_true, p_pred)])


def compute_rte_distance(p_true: np.ndarray, p_pred: np.ndarray, dist_m: float = RTE_DIST_M) -> float:
    """RTE over every 10 m walked."""
    return _rmse([rte_distance_sq_errors(p_true, p_pred, dist_m)])


def compute_rte_time(p_true: np.ndarray, p_pred: np.ndarray, n_steps: int = RTE_TIME_STEPS) -> float:
    """RTE over every 60 windows, about 60 s."""
    return _rmse([rte_time_sq_errors(p_true, p_pred, n_steps)])


def evaluate_walk(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_init: np.ndarray | None = None,
    segment_ids: np.ndarray | None = None,
    segment_pos_init: list[np.ndarray] | None = None,
) -> dict:
    """Score one walk. Each gap free segment starts from its own true position."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    if segment_ids is None:
        start = np.zeros(2) if pos_init is None else np.asarray(pos_init, dtype=np.float64)
        segment_ids = np.zeros(len(y_true), dtype=np.int64)
        segment_pos_init = [start]
    record = {"segment_ids": np.asarray(segment_ids), "segment_pos_init": segment_pos_init}

    paths_true = reconstruct_trajectory(record, y_true)
    paths_pred = reconstruct_trajectory(record, y_pred)

    ate_sq, rte_d_sq, rte_t_sq, end_errs, dists = [], [], [], [], []
    for pt, pp in zip(paths_true, paths_pred):
        ate_sq.append(ate_sq_errors(pt, pp))
        rte_d_sq.append(rte_distance_sq_errors(pt, pp))
        rte_t_sq.append(rte_time_sq_errors(pt, pp))
        end_errs.append(float(np.linalg.norm(pp[-1] - pt[-1])))
        dists.append(float(np.linalg.norm(np.diff(pt, axis=0), axis=1).sum()))

    win_err = per_window_errors(y_true, y_pred)
    total_dist = float(sum(dists))
    return {
        "per_window_err_m": float(win_err.mean()),
        "per_window_err_median_m": float(np.median(win_err)),
        "ate_m": _rmse(ate_sq),
        "rte_10m_m": _rmse(rte_d_sq),
        "rte_60s_m": _rmse(rte_t_sq),
        "final_err_m": float(np.mean(end_errs)),
        "drift_pct": float(100.0 * sum(end_errs) / total_dist) if total_dist > 0 else float("nan"),
        "total_dist_m": total_dist,
        "n_windows": int(len(y_true)),
        "n_segments": len(paths_true),
        "paths_true": paths_true,
        "paths_pred": paths_pred,
    }


def _nanmean(values: list[float]) -> float:
    vals = [v for v in values if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _average(items: list[dict]) -> dict:
    out = {"n_walks": len(items)}
    for key in METRIC_KEYS:
        out[key] = round(_nanmean([m[key] for m in items]), 4)
    return out


def summarize_results(walk_metrics: list[dict]) -> dict:
    """Average over walks, overall and per placement."""
    grouped = defaultdict(list)
    for m in walk_metrics:
        grouped[m.get("placement", "other")].append(m)

    summary = _average(walk_metrics)
    summary["by_placement"] = {pl: _average(items) for pl, items in sorted(grouped.items())}
    summary["per_walk"] = [
        {
            "walk_name": m.get("walk_name"),
            "placement": m.get("placement"),
            "total_dist_m": round(m["total_dist_m"], 2),
            "n_segments": m["n_segments"],
            **{k: round(m[k], 4) for k in METRIC_KEYS},
        }
        for m in walk_metrics
    ]
    return summary


def save_benchmark(model_key: str, summary: dict, results_path: Path | str = RESULTS_PATH) -> None:
    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[model_key] = summary
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)
