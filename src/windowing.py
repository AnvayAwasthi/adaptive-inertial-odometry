import json
from collections import defaultdict
from pathlib import Path
import numpy as np

try:
    from src.preprocessing import DEFAULT_ORI_PREFIX, get_ridi_files, load_ridi_walk
except ModuleNotFoundError:
    from preprocessing import DEFAULT_ORI_PREFIX, get_ridi_files, load_ridi_walk


WINDOW_SIZE = 200
TRAIN_STRIDE = 100
EVAL_STRIDE = 200
SEED = 42


def get_placement(walk_name: str) -> str:
    """Identify phone placement (hand, bag, leg, body) from the RIDI folder name."""
    name = walk_name.lower()
    for placement in ("hand", "bag", "leg", "body"):
        if placement in name:
            return placement
    return "other"


def create_or_load_splits(
    files: list[Path],
    splits_path: str = "data/splits.json",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> dict[str, list[str]]:
    """
    Create (or reload) a deterministic 70/15/15 walk-level split stratified by placement.
    Splitting whole walks prevents data leakage between train, val, and test.
    """
    splits_file = Path(splits_path)
    if splits_file.exists():
        with open(splits_file, "r", encoding="utf-8") as f:
            return json.load(f)

    grouped: dict[str, list[str]] = defaultdict(list)
    for path in files:
        walk_name = path.parent.parent.name
        grouped[get_placement(walk_name)].append(walk_name)

    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}

    for placement in sorted(grouped.keys()):
        walks = sorted(grouped[placement])
        perm = rng.permutation(len(walks))
        shuffled = [walks[i] for i in perm]

        n = len(shuffled)
        n_train = int(round(train_ratio * n))
        n_val = int(round(val_ratio * n))

        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train : n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val :])

    for key in splits:
        splits[key].sort()

    splits_file.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_file, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    return splits


def slice_walk_windows(
    walk: dict,
    window_size: int = WINDOW_SIZE,
    stride: int = EVAL_STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Slice one preprocessed walk into (window_size, 6) IMU chunks and (2,) displacement targets.
    Skips any window that spans a timestamp dropout (gap_idx).

    Returns X, y, starts, segment_ids, skipped. segment_ids[k] numbers the run of
    consecutive kept windows that window k belongs to: it increments whenever windows
    were skipped, so displacements must only be chained within one segment.
    """
    imu = walk["imu_world"]
    pos = walk["pos"]
    gap_idx = walk["gap_idx"]
    n = len(imu)

    X_list = []
    y_list = []
    starts = []
    segment_ids = []
    skipped = 0
    segment = 0
    broke = False

    for start in range(0, n - window_size, stride):
        end_next = start + window_size

        if len(gap_idx) and np.any((gap_idx >= start) & (gap_idx < end_next)):
            skipped += 1
            broke = True
            continue

        if broke and starts:
            segment += 1
        broke = False

        X_list.append(imu[start:end_next])
        y_list.append(pos[end_next] - pos[start])
        starts.append(start)
        segment_ids.append(segment)

    if not X_list:
        return (
            np.empty((0, window_size, 6), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            skipped,
        )

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    return X, y, np.asarray(starts, dtype=np.int64), np.asarray(segment_ids, dtype=np.int64), skipped


def reconstruct_trajectory(walk_record: dict, y_pred: np.ndarray) -> list[np.ndarray]:
    """
    Chain predicted per-window displacements into 2D trajectories, one per segment.

    Each segment starts at its Tango anchor position (segment_pos_init) and is
    cumulatively summed; no displacement is ever chained across a skipped gap.
    Only meaningful for EVAL_STRIDE == window_size (non-overlapping windows).
    Returns a list of (n_windows_in_segment + 1, 2) arrays.
    """
    seg_ids = walk_record["segment_ids"]
    trajectories = []
    for seg, anchor in enumerate(walk_record["segment_pos_init"]):
        steps = np.asarray(y_pred)[seg_ids == seg]
        trajectories.append(np.vstack([anchor, anchor + np.cumsum(steps, axis=0)]))
    return trajectories


def build_dataset(
    ridi_dir: str = "data/ridi",
    splits_path: str = "data/splits.json",
    window_size: int = WINDOW_SIZE,
    ori_prefix: str = DEFAULT_ORI_PREFIX,
) -> dict[str, dict]:
    """Load all walks, assign them via splits.json, and return windowed train/val/test arrays."""
    files = get_ridi_files(ridi_dir)
    splits = create_or_load_splits(files, splits_path=splits_path)
    path_by_name = {p.parent.parent.name: p for p in files}

    stride_map = {
        "train": TRAIN_STRIDE,
        "val": EVAL_STRIDE,
        "test": EVAL_STRIDE,
    }

    dataset = {}
    missing = sorted(set().union(*splits.values()) - set(path_by_name))
    if missing:
        raise KeyError(f"{splits_path} lists walks not found under {ridi_dir}: {missing}. "
                       "Delete it to regenerate the split.")

    for split_name in ("train", "val", "test"):
        X_parts, y_parts, walk_records = [], [], []
        total_skipped = 0

        for walk_name in splits[split_name]:
            walk = load_ridi_walk(path_by_name[walk_name], ori_prefix=ori_prefix)
            X_w, y_w, starts_w, seg_w, skipped_w = slice_walk_windows(
                walk,
                window_size=window_size,
                stride=stride_map[split_name],
            )
            total_skipped += skipped_w
            if len(X_w) > 0:
                X_parts.append(X_w)
                y_parts.append(y_w)
                walk_records.append({
                    "walk_name": walk_name,
                    "placement": get_placement(walk_name),
                    "X": X_w,
                    "y": y_w,
                    "starts": starts_w,
                    "segment_ids": seg_w,
                    "segment_pos_init": [walk["pos"][starts_w[seg_w == s][0]] for s in range(seg_w.max() + 1)],
                    "pos_init": walk["pos"][starts_w[0]],
                    "has_gap": len(walk["gap_idx"]) > 0,
                })

        if not X_parts:
            raise ValueError(f"No windows produced for split '{split_name}'")
        dataset[split_name] = {
            "X": np.concatenate(X_parts, axis=0),
            "y": np.concatenate(y_parts, axis=0),
            "walks": walk_records,
            "skipped_windows": total_skipped,
        }

    return dataset


if __name__ == "__main__":
    data = build_dataset()
    for split_name in ("train", "val", "test"):
        info = data[split_name]
        print(
            f"{split_name.upper():5s} | walks: {len(info['walks']):2d} | "
            f"X shape: {str(info['X'].shape):16s} | y shape: {str(info['y'].shape):12s} | "
            f"skipped gap windows: {info['skipped_windows']}"
        )