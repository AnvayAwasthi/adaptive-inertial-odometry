import numpy as np

try:
    from src.preprocessing import quat_conj, quat_rotate
    from src.windowing import WINDOW_SIZE
    from src.baselines import detect_steps
except ModuleNotFoundError:
    from preprocessing import quat_conj, quat_rotate
    from windowing import WINDOW_SIZE
    from baselines import detect_steps


FFT_LEN = 1024
STEP_BAND_HZ = (0.5, 4.0)
BANDS_HZ = ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0))
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
PERCENTILES = (10, 50, 90)


def _feature_names() -> list[str]:
    names = []
    for ch in CHANNELS:
        names += [f"{ch}_mean", f"{ch}_std", f"{ch}_min", f"{ch}_max"] + [f"{ch}_p{p}" for p in PERCENTILES]
    names += ["acc_h_mag_mean", "acc_h_mag_std", "acc_mag_mean", "acc_mag_std"]
    names += ["corr_ax_az", "corr_ay_az", "corr_ax_ay", "corr_ax_daz", "corr_ay_daz"]
    names += ["az_step_freq_hz", "az_step_power_frac"]
    names += [f"{ch}_band_{lo}_{hi}hz" for ch in ("ax", "ay", "az") for lo, hi in BANDS_HZ]
    names += ["steps", "grav_phone_x", "grav_phone_y", "grav_phone_z"]
    return names


FEATURE_NAMES = _feature_names()


def rotate_xy(xy: np.ndarray, angle) -> np.ndarray:
    """Rotate 2D vectors (..., 2) counterclockwise by angle in radians."""
    c, s = np.cos(angle), np.sin(angle)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def window_angles(ori_world: np.ndarray, starts: np.ndarray, window_size: int = WINDOW_SIZE) -> np.ndarray:
    """Phone heading per window: the z twist of each sample's orientation, averaged over the window."""
    w, z = ori_world[:, 0], ori_world[:, 3]
    twist = np.concatenate([[0.0], np.cumsum((w + 1j * z) ** 2)])
    return np.angle(twist[starts + window_size] - twist[starts])


def _window_mean(values: np.ndarray, starts: np.ndarray, window_size: int) -> np.ndarray:
    csum = np.concatenate([np.zeros((1,) + values.shape[1:]), np.cumsum(values, axis=0)])
    return (csum[starts + window_size] - csum[starts]) / window_size


def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).mean(axis=1) / (a.std(axis=1) * b.std(axis=1) + 1e-9)


def _gravity_in_phone(walk: dict) -> np.ndarray:
    q = walk["ori_world"]
    return quat_rotate(quat_conj(q), np.tile([0.0, 0.0, 1.0], (len(q), 1)))


def phone_frame_windows(walk: dict, window_size: int = WINDOW_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """IMU windows (n_windows, window_size, 6) with x and y turned into the phone heading frame, plus the angles."""
    starts = walk["starts"]
    angles = window_angles(walk["ori_world"], starts, window_size)
    win = walk["imu_world"][starts[:, None] + np.arange(window_size)]
    win[..., 0:2] = rotate_xy(win[..., 0:2], -angles[:, None])
    win[..., 3:5] = rotate_xy(win[..., 3:5], -angles[:, None])
    return win, angles


def walk_features(walk: dict, prominence: float, window_size: int = WINDOW_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix (n_windows, n_features) in the phone heading frame, plus each window's heading angle."""
    starts = walk["starts"]
    win, angles = phone_frame_windows(walk, window_size)
    ax, ay, az = win[..., 0], win[..., 1], win[..., 2]

    cols = []
    for k in range(6):
        ch = win[..., k]
        cols += [ch.mean(axis=1), ch.std(axis=1), ch.min(axis=1), ch.max(axis=1)]
        cols += list(np.percentile(ch, PERCENTILES, axis=1))

    acc_h = np.hypot(ax, ay)
    acc_mag = np.linalg.norm(win[..., 0:3], axis=-1)
    cols += [acc_h.mean(axis=1), acc_h.std(axis=1), acc_mag.mean(axis=1), acc_mag.std(axis=1)]

    daz = np.gradient(az, axis=1)
    cols += [_corr(ax, az), _corr(ay, az), _corr(ax, ay), _corr(ax, daz), _corr(ay, daz)]

    freqs = np.fft.rfftfreq(FFT_LEN, d=1.0 / walk["fs"])
    power = np.abs(np.fft.rfft(win[..., 0:3] - win[..., 0:3].mean(axis=1, keepdims=True), n=FFT_LEN, axis=1)) ** 2
    step_band = (freqs >= STEP_BAND_HZ[0]) & (freqs <= STEP_BAND_HZ[1])
    az_band = power[:, step_band, 2]
    cols += [freqs[step_band][az_band.argmax(axis=1)], az_band.max(axis=1) / (power[..., 2].sum(axis=1) + 1e-9)]
    for k in range(3):
        for lo, hi in BANDS_HZ:
            cols.append(power[:, (freqs >= lo) & (freqs < hi), k].sum(axis=1) / window_size)

    peaks = detect_steps(walk, prominence)
    cols.append(np.searchsorted(peaks, starts + window_size) - np.searchsorted(peaks, starts))

    cols += list(_window_mean(_gravity_in_phone(walk), starts, window_size).T)

    features = np.column_stack(cols).astype(np.float32)
    assert features.shape[1] == len(FEATURE_NAMES)
    return features, angles


def add_features(walks: list[dict], prominence: float) -> list[dict]:
    """Attach features, heading angles and phone frame targets to each walk from baselines.load_split."""
    for w in walks:
        w["features"], w["angles"] = walk_features(w, prominence)
        w["y_frame"] = rotate_xy(w["y_true"], -w["angles"])
    return walks
