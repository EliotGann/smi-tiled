"""Critical-dimension SAXS: rocking series to order-resolved peak tables."""

import numpy as np
import xarray as xr

from .derived.peakfit import PeakDef, fit_peak_across_frames
from .spectroscopy import HC_EV_NM, _vector


def detector_strip(images, *, center_row, half_width=5):
    """Sum a horizontal detector strip; half_width follows the notebook's half-open convention."""
    lo, hi = int(center_row) - half_width, int(center_row) + half_width
    if not isinstance(half_width, int) or not 0 <= lo < hi <= images.shape[-2]:
        raise ValueError("strip must be within detector rows")
    return np.asarray(images[..., lo:hi, :], dtype=float).sum(axis=-2)


def fit_rotation_zero(phi_deg, peak_positions):
    """Infer a phi offset from one tracked symmetric order (in positive pixels or q).

    Returns the angular intercept and slope of the signed arccos(min/position)
    diagnostic used in Freychet_12. Reject one-sided scans.
    """
    phi = np.asarray(phi_deg, float)
    pos = _vector(peak_positions, len(phi), "positions")
    ok = np.isfinite(phi) & np.isfinite(pos) & (pos > 0)
    if not (np.any(phi[ok] < 0) and np.any(phi[ok] > 0)) or ok.sum() < 3:
        raise ValueError("need a tracked positive peak on both sides of zero")
    measured = np.sign(phi[ok]) * np.degrees(
        np.arccos(np.clip(pos[ok].min() / pos[ok], 0, 1))
    )
    slope, offset = np.polyfit(phi[ok], measured, 1)
    return float(offset), float(slope)


def direct_beam_center(image, *, region=None, background=0.0):
    """Intensity-weighted (row,column) center on a recorded direct-beam frame."""
    from .spectroscopy import _roi_slices

    data = np.asarray(image, float)
    if data.ndim != 2:
        raise ValueError("select a single direct-beam image")
    region = (0, data.shape[0], 0, data.shape[1]) if region is None else region
    rows, cols = _roi_slices(data.shape, region)
    weights = data[rows, cols] - background
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if weights.sum() == 0:
        raise ValueError("no positive direct beam in selected ROI")
    return (
        np.average(np.arange(rows.start, rows.stop), weights=weights.sum(axis=1)),
        np.average(np.arange(cols.start, cols.stop), weights=weights.sum(axis=0)),
    )


def diffraction_orders(
    profiles,
    phi_deg,
    *,
    energy_ev,
    pitch_nm,
    center_col,
    distance_mm,
    pixel_mm=0.172,
    orders=range(2, 11),
    half_window=7,
    phi_offset_deg=0.0,
    substrate_optical_depth=None,
):
    """Fit grating orders in strip profiles; report measured and predicted q separately.

    Uses the forward flat-detector angular mapping (not the small-angle
    approximation), Gaussian+linear fits, and the notebook's predicted
    order projection. `substrate_optical_depth` is thickness times linear
    attenuation coefficient in matching units; enable the footprint correction
    by passing zero optical depth. Failed fits have NaN fit parameters.
    """
    data = np.atleast_2d(np.asarray(profiles, float))
    orders = np.asarray(list(orders))
    if (
        data.ndim != 2
        or min(distance_mm, pixel_mm, pitch_nm) <= 0
        or not np.isfinite([distance_mm, pixel_mm, pitch_nm, center_col]).all()
    ):
        raise ValueError("invalid flat detector geometry or pitch")
    if (
        orders.ndim != 1
        or not orders.size
        or orders.dtype.kind not in "iu"
        or (orders <= 0).any()
        or len(set(orders)) != len(orders)
    ):
        raise ValueError("provide distinct positive diffraction orders")
    if not isinstance(half_window, int) or half_window < 2:
        raise ValueError("peak window must span at least five pixels")
    phi = _vector(phi_deg, len(data), "phi_deg") + phi_offset_deg
    energy = _vector(energy_ev, len(data), "energy_ev")
    if not np.all(
        np.isfinite(phi) & (abs(phi) < 90) & np.isfinite(energy) & (energy > 0)
    ):
        raise ValueError("require finite |phi| < 90 degrees and positive energy")
    angle = np.radians(phi)
    cos = np.cos(angle)
    corrected = data.copy()
    if substrate_optical_depth is not None:
        if not np.isfinite(substrate_optical_depth) or substrate_optical_depth < 0:
            raise ValueError("invalid optical depth")
        corrected *= (cos * np.exp(substrate_optical_depth * (1 / cos - 1)))[:, None]
    wavelength = HC_EV_NM / energy
    tth = np.arctan((np.arange(data.shape[1]) - center_col) * pixel_mm / distance_mm)
    q = 4 * np.pi * np.sin(tth / 2)[None, :] / wavelength[:, None]
    expected = 2 * np.pi * orders[None, :] / (pitch_nm * cos[:, None])
    output = {
        k: np.full(expected.shape, np.nan)
        for k in ("amplitude", "center", "area", "fwhm", "window_max")
    }
    success = np.zeros(expected.shape, bool)
    for i, axis in enumerate(q):
        for j, target in enumerate(expected[i]):
            if not axis[0] < target < axis[-1]:
                continue
            idx = int(np.argmin(abs(axis - target)))
            lo = max(0, idx - half_window)
            hi = min(len(axis) - 1, idx + half_window)
            v = corrected[i, lo : hi + 1]
            finite = v[np.isfinite(v)]
            if finite.size < 4:
                continue
            output["window_max"][i, j] = finite.max()
            spec = PeakDef(f"order-{orders[j]}", axis[lo], axis[hi], bg_factor=1.0)
            fitted = fit_peak_across_frames(axis, corrected[i], spec)
            success[i, j] = fitted["success"][0]
            if success[i, j]:
                for k in ("amplitude", "center", "area", "fwhm"):
                    output[k][i, j] = fitted[k][0]
    shape = ("event", "order")
    result = xr.Dataset(
        {k: (shape, v) for k, v in output.items()},
        coords={
            "order": orders,
            "phi_deg": ("event", phi),
            "energy_ev": ("event", energy),
        },
        attrs={
            "pitch_nm": float(pitch_nm),
            "phi_offset_deg": float(phi_offset_deg),
            "geometry": "flat detector",
            "distance_mm": float(distance_mm),
            "center_col": float(center_col),
            "pixel_mm": float(pixel_mm),
        },
    )
    sine = expected * wavelength[:, None] / (4 * np.pi)
    exit_angle = 2 * np.arcsin(np.where(abs(sine) <= 1, sine, np.nan))
    rotation = angle[:, None] + exit_angle
    result["predicted_q"] = (shape, expected, {"units": "nm^-1"})
    result["success"] = (shape, success)
    result["predicted_qx"] = (shape, expected * np.cos(rotation), {"units": "nm^-1"})
    result["predicted_qz"] = (shape, expected * np.sin(rotation), {"units": "nm^-1"})
    result["strip_intensity"] = (("event", "column"), corrected)
    result["raw_strip"] = (("event", "column"), data)
    result["measured_phi_deg"] = ("event", phi - phi_offset_deg)
    result["q"] = (("event", "column"), q, {"units": "nm^-1"})
    if substrate_optical_depth is not None:
        result.attrs["substrate_optical_depth"] = float(substrate_optical_depth)
    return result
