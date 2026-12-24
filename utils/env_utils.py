from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, welch

DEFAULT_TIME_COLUMN = "time_s"
DEFAULT_FORCE_COLUMN = "contact_force_N"
DEFAULT_CUTOFF_HZ = 20.0
DEFAULT_ORDER = 6
PSD_DF_HZ = 0.25


def filter_contact_force(
    time_s: np.ndarray,
    force_n: np.ndarray,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    order: int = DEFAULT_ORDER,
) -> np.ndarray:
    """Apply a single-pass Butterworth filter to a complete offline trajectory."""
    time_s = np.asarray(time_s, dtype=float)
    force_n = np.asarray(force_n, dtype=float)
    if time_s.ndim != 1 or force_n.ndim != 1 or time_s.size != force_n.size:
        raise ValueError(
            "time and force must be one-dimensional arrays of equal length"
        )
    if time_s.size < 2:
        raise ValueError("at least two samples are required to infer the sample rate")
    if not np.isfinite(time_s).all() or not np.isfinite(force_n).all():
        raise ValueError("time and force must contain only finite values")

    dt = np.diff(time_s)
    if (dt <= 0).any() or not np.allclose(
        dt, dt[0], rtol=1e-6, atol=max(abs(dt[0]) * 1e-9, 1e-12)
    ):
        raise ValueError(
            "time samples must be strictly increasing and uniformly spaced"
        )
    if not np.isfinite(cutoff_hz) or cutoff_hz <= 0:
        raise ValueError(f"cutoff_hz must be positive and finite, got {cutoff_hz}")
    if isinstance(order, bool) or int(order) != order or order <= 0:
        raise ValueError(f"order must be a positive integer, got {order}")

    fs = 1.0 / dt[0]
    if cutoff_hz >= fs / 2.0:
        raise ValueError(
            f"cutoff_hz must be below Nyquist ({fs / 2.0:g} Hz), got {cutoff_hz}"
        )

    sos = butter(int(order), cutoff_hz, fs=fs, output="sos")
    zi = sosfilt_zi(sos) * force_n[0]
    return sosfilt(sos, force_n, zi=zi)[0]


def _leading_contact_force(
    time_s: np.ndarray | None,
    force_n: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if time_s is None and force_n is None:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    if time_s is None or force_n is None:
        raise ValueError("warmup time and force must be provided together")
    time_s = np.asarray(time_s, dtype=np.float64)
    force_n = np.asarray(force_n, dtype=np.float64)
    if time_s.ndim != 1 or force_n.ndim != 1 or time_s.size != force_n.size:
        raise ValueError(
            "warmup time and force must be one-dimensional arrays of equal length"
        )
    return time_s, force_n


def filtered_contact_force_window(
    time_s: np.ndarray,
    force_n: np.ndarray,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    *,
    warmup_time_s: np.ndarray | None = None,
    warmup_force_n: np.ndarray | None = None,
) -> np.ndarray:
    """Return the analysis-window force after 20 Hz low-pass filtering."""
    empty = np.empty(0, dtype=np.float64)
    time_s = np.asarray(time_s, dtype=np.float64)
    force_n = np.asarray(force_n, dtype=np.float64)
    if force_n.size < 2:
        return empty
    warm_time, warm_force = _leading_contact_force(warmup_time_s, warmup_force_n)
    if warm_force.size:
        time_s = np.concatenate((warm_time, time_s))
        force_n = np.concatenate((warm_force, force_n))
    try:
        filtered = filter_contact_force(time_s, force_n, cutoff_hz=cutoff_hz)
    except ValueError:
        return empty
    window = np.asarray(filtered[warm_force.size :], dtype=np.float64)
    if window.size < 2:
        return empty
    return window


def filtered_contact_force_sample_std(
    time_s: np.ndarray,
    force_n: np.ndarray,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    *,
    warmup_time_s: np.ndarray | None = None,
    warmup_force_n: np.ndarray | None = None,
) -> float:
    window = filtered_contact_force_window(
        time_s,
        force_n,
        cutoff_hz=cutoff_hz,
        warmup_time_s=warmup_time_s,
        warmup_force_n=warmup_force_n,
    )
    if window.size < 2:
        return float("nan")
    return float(window.std(ddof=1))


def contact_force_psd(
    time_s: np.ndarray,
    force_n: np.ndarray,
    *,
    fmax_hz: float = DEFAULT_CUTOFF_HZ,
    df_hz: float = PSD_DF_HZ,
) -> dict[str, np.ndarray | float]:
    empty: dict[str, np.ndarray | float] = {
        "freq_Hz": np.empty(0, dtype=np.float64),
        "psd_N2_Hz": np.empty(0, dtype=np.float64),
        "band_power_N2": float("nan"),
    }
    time_s = np.asarray(time_s, dtype=np.float64)
    force_n = np.asarray(force_n, dtype=np.float64)
    if (
        time_s.ndim != 1
        or force_n.ndim != 1
        or time_s.size != force_n.size
        or time_s.size < 2
    ):
        return empty
    if not np.isfinite(time_s).all() or not np.isfinite(force_n).all():
        return empty
    dt = float(time_s[1] - time_s[0])
    if not np.isfinite(dt) or dt <= 0:
        return empty
    if not np.isfinite(fmax_hz) or fmax_hz <= 0 or not np.isfinite(df_hz) or df_hz <= 0:
        return empty
    fs = 1.0 / dt
    nperseg = min(int(force_n.size), max(256, int(round(fs / df_hz))))
    freq, pxx = welch(
        force_n - force_n.mean(), fs=fs, nperseg=nperseg, scaling="density"
    )
    band = (freq >= 0.0) & (freq <= fmax_hz)
    if not np.any(band):
        return empty
    freq_b = np.asarray(freq[band], dtype=np.float64)
    pxx_b = np.asarray(pxx[band], dtype=np.float64)
    return {
        "freq_Hz": freq_b,
        "psd_N2_Hz": pxx_b,
        "band_power_N2": float(np.trapezoid(pxx_b, freq_b)),
    }


def span_pass_frequency_hz(speed_kmh: float, span_m: float) -> float:
    speed_mps = float(speed_kmh) / 3.6
    span_m = float(span_m)
    if (
        not np.isfinite(speed_mps)
        or speed_mps <= 0.0
        or not np.isfinite(span_m)
        or span_m <= 0.0
    ):
        return float("nan")
    return speed_mps / span_m


def interpolate_psd_at_hz(
    freq_hz: np.ndarray, psd_n2_hz: np.ndarray, f_hz: float
) -> float:
    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    psd_n2_hz = np.asarray(psd_n2_hz, dtype=np.float64)
    f_hz = float(f_hz)
    if (
        freq_hz.size < 2
        or psd_n2_hz.size != freq_hz.size
        or not np.isfinite(f_hz)
        or f_hz < freq_hz[0]
        or f_hz > freq_hz[-1]
    ):
        return float("nan")
    return float(np.interp(f_hz, freq_hz, psd_n2_hz))


def contact_force_spf_metrics(
    freq_hz: np.ndarray,
    psd_n2_hz: np.ndarray,
    *,
    speed_kmh: float,
    span_m: float,
) -> dict[str, float]:
    empty = {
        "spf_Hz": float("nan"),
        "spf_spatial_1_per_m": float("nan"),
        "fc_psd_spf_N2_Hz": float("nan"),
        "fc_psd_spf_N2_per_m": float("nan"),
    }
    span_m = float(span_m)
    speed_kmh = float(speed_kmh)
    spf_hz = span_pass_frequency_hz(speed_kmh, span_m)
    if not np.isfinite(spf_hz) or not np.isfinite(span_m) or span_m <= 0.0:
        return empty
    density_hz = interpolate_psd_at_hz(freq_hz, psd_n2_hz, spf_hz)
    speed_mps = speed_kmh / 3.6
    density_spatial = (
        density_hz * speed_mps if np.isfinite(density_hz) else float("nan")
    )
    return {
        "spf_Hz": spf_hz,
        "spf_spatial_1_per_m": 1.0 / span_m,
        "fc_psd_spf_N2_Hz": density_hz,
        "fc_psd_spf_N2_per_m": density_spatial,
    }


def contact_force_metrics(time_s: np.ndarray, force_n: np.ndarray) -> dict[str, float]:
    """Return 20 Hz filtered and contact-loss trajectory metrics."""
    time_s = np.asarray(time_s, dtype=float)
    force_n = np.asarray(force_n, dtype=float)
    filtered = filter_contact_force(time_s, force_n)
    dt = float(time_s[1] - time_s[0])
    longest_loss = current_loss = 0
    for offline in force_n <= 0.0:
        current_loss = current_loss + 1 if offline else 0
        longest_loss = max(longest_loss, current_loss)
    return {
        "filtered_mean_N": float(filtered.mean()),
        "filtered_std_N": float(filtered.std()),
        "filtered_min_N": float(filtered.min()),
        "filtered_max_N": float(filtered.max()),
        "loss_fraction": float((force_n <= 0.0).mean()),
        "longest_loss_s": longest_loss * dt,
    }


def filter_csv(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    time_column: str = DEFAULT_TIME_COLUMN,
    force_column: str = DEFAULT_FORCE_COLUMN,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    order: int = DEFAULT_ORDER,
) -> Path:
    """Read a raw trajectory CSV and write it with one filtered-force column."""
    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.with_name(
            f"{input_path.stem}_filtered{input_path.suffix}"
        )
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")

    frame = pd.read_csv(input_path)
    missing = [
        column for column in (time_column, force_column) if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"missing required CSV column(s): {', '.join(missing)}")
    filtered_column = f"{force_column}_filtered"
    frame[filtered_column] = filter_contact_force(
        frame[time_column].to_numpy(),
        frame[force_column].to_numpy(),
        cutoff_hz=cutoff_hz,
        order=order,
    )
    frame.to_csv(output_path, index=False)
    return output_path
