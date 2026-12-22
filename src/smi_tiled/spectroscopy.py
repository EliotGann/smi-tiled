"""Scalar/ROI reductions. Angles in degrees, photon energy in eV, q in nm⁻¹."""

from __future__ import annotations

import numpy as np
import xarray as xr

HC_EV_NM = 1239.841984


def _vector(value, size, name):
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        return np.full(size, a.item())
    if a.shape != (size,):
        raise ValueError(f"{name} must be scalar or have {size} event values")
    return a


def _ratio(signal, reference):
    valid = np.isfinite(signal) & np.isfinite(reference) & (reference > 0)
    return np.divide(
        signal, reference, out=np.full(np.shape(signal), np.nan), where=valid
    )


def attenuation_crossovers(
    angle_deg, raw, attenuation, *, window_points=3, reference_level=None
):
    """Estimate gains correcting nominal attenuation using local log-linear fits.

    `reference_level` is a physical attenuation factor, not a row index. By
    default the last acquired factor is the anchor. Segments shorter than
    three points are omitted, and unsupported levels have NaN factors.
    """
    x = np.asarray(angle_deg, float)
    if (
        x.ndim != 1
        or not x.size
        or not isinstance(window_points, (int, np.integer))
        or window_points < 3
    ):
        raise ValueError(
            "need an angle vector and at least three points per fit window"
        )
    a = _vector(attenuation, len(x), "attenuation")
    y = _vector(raw, len(x), "raw") * a
    if not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError("attenuation levels must be finite and positive")
    anchor = a[-1] if reference_level is None else float(reference_level)
    all_levels = np.unique(a)
    bounds = np.r_[0, np.flatnonzero(np.diff(a)) + 1, len(a)]
    keep = np.repeat(np.diff(bounds) >= 3, np.diff(bounds))
    x, y, a = x[keep], y[keep], a[keep]
    levels, index = np.unique(a, return_inverse=True)
    if anchor not in levels:
        raise ValueError("reference level missing after excluding short segments")
    changes = np.flatnonzero(np.diff(index)) + 1
    bounds = np.r_[0, changes, len(a)]
    matrix = np.zeros((len(changes), len(levels)))
    delta = np.empty(len(changes))
    midpoints = (x[changes - 1] + x[changes]) / 2
    for row, (idx, mid) in enumerate(zip(changes, midpoints)):
        pred = []
        for sl in (
            slice(max(bounds[row], idx - window_points), idx),
            slice(idx, min(bounds[row + 2], idx + window_points)),
        ):
            xx, yy = x[sl] - mid, y[sl]
            valid = np.isfinite(xx) & np.isfinite(yy) & (yy > 0)
            if np.unique(xx[valid]).size < 3:
                raise ValueError(
                    f"insufficient positive data around crossover at {mid:g} degrees"
                )
            pred.append(np.polyfit(xx[valid], np.log(yy[valid]), 1)[1])
        matrix[row, index[idx - 1]], matrix[row, index[idx]] = -1.0, 1.0
        delta[row] = pred[0] - pred[1]
    free = levels != anchor
    gains = np.ones(len(levels))
    if free.any():
        solution, _, rank, _ = np.linalg.lstsq(matrix[:, free], delta, rcond=None)
        if rank != free.sum():
            raise ValueError("attenuator transitions are disconnected")
        gains[free] = np.exp(solution)
    factors = np.full(len(all_levels), np.nan)
    factors[np.searchsorted(all_levels, levels)] = gains
    return xr.Dataset(
        {
            "factor": ("level", factors),
            "switch_angle": ("switch", midpoints, {"units": "degree"}),
            "left_level": ("switch", a[changes - 1]),
            "right_level": ("switch", a[changes]),
            "log_residual": ("switch", matrix @ np.log(gains) - delta),
        },
        coords={"level": all_levels},
        attrs={"window_points": window_points, "reference_level": anchor},
    )


def attenuation_table(
    angle_deg, raw, attenuation, *, windows=(3, 5, 7), reference_level=None
):
    """Window-sensitivity table of fitted factors; preserve the physical level labels."""
    windows = list(windows)
    if not windows or len(set(windows)) != len(windows):
        raise ValueError("provide distinct crossover fit windows")
    return xr.concat(
        [
            attenuation_crossovers(
                angle_deg,
                raw,
                attenuation,
                window_points=w,
                reference_level=reference_level,
            )
            for w in windows
        ],
        dim=xr.IndexVariable("window", windows),
        join="exact",
    )


def reflectivity(
    angle_deg,
    raw,
    *,
    energy_ev,
    attenuation=1.0,
    direct_beam=None,
    fit_crossovers=False,
    window_points=3,
    reference_level=None,
):
    """Return raw, nominal and corrected intensities; R only with a direct-beam reference."""
    y = np.asarray(raw, float)
    if y.ndim != 1 or not y.size:
        raise ValueError("raw must be a nonempty vector")
    x = _vector(angle_deg, len(y), "angle")
    energy = _vector(energy_ev, len(y), "energy_ev")
    a = _vector(attenuation, len(y), "attenuation")
    if np.any(~np.isfinite(energy) | (energy <= 0)) or np.any(
        ~np.isfinite(a) | (a <= 0)
    ):
        raise ValueError("energy and attenuation must be positive and finite")
    nominal = np.where(y >= 0, y, np.nan) * a
    result = xr.Dataset(
        {
            "raw": ("event", y),
            "attenuation": ("event", a),
            "nominal": ("event", nominal),
        },
        coords={
            "alpha": ("event", x, {"units": "degree"}),
            "energy": ("event", energy, {"units": "eV"}),
            "qz": (
                "event",
                4 * np.pi * energy / HC_EV_NM * np.sin(np.radians(x)),
                {"units": "nm^-1"},
            ),
        },
    )
    if fit_crossovers:
        fit = attenuation_crossovers(
            x, y, a, window_points=window_points, reference_level=reference_level
        )
        result = xr.merge([result, fit])
        result.attrs.update(fit.attrs)
        nominal = nominal * fit.factor.values[np.searchsorted(fit.level.values, a)]
    result["corrected"] = ("event", nominal)
    if direct_beam is not None:
        incident = _vector(direct_beam, len(y), "direct_beam")
        result["direct_beam"] = ("event", incident)
        result["R"] = ("event", _ratio(nominal, incident))
    return result


def reference_normalize(axis, signal, reference_axis, reference):
    """Interpolate a reference only over its observed overlap; reject duplicate abscissae."""
    x, y = np.asarray(reference_axis, float), np.asarray(reference, float)
    if x.ndim != 1 or x.shape != y.shape or np.any(~np.isfinite(x)) or len(x) < 2:
        raise ValueError(
            "need at least two finite reference coordinates and corresponding values"
        )
    order = np.argsort(x)
    x, y = x[order], y[order]
    if np.any(np.diff(x) <= 0):
        raise ValueError("choose how to aggregate repeated reference coordinates")
    y = np.where(np.isfinite(y) & (y > 0), y, np.nan)
    return _ratio(
        np.asarray(signal, float), np.interp(axis, x, y, left=np.nan, right=np.nan)
    )


def absorption_spectrum(
    energy_ev, signal, *, monitor=None, reference=None, display_scale=None
):
    """Reduce a recorded yield; reference=(energy_eV, yield) or event-aligned yield."""
    y = np.asarray(signal, float)
    if y.ndim != 1 or not y.size:
        raise ValueError("signal must be a nonempty event vector")
    energy = _vector(energy_ev, len(y), "energy")
    if not np.all(np.isfinite(energy) & (energy > 0)):
        raise ValueError("invalid energy in eV")
    out = xr.Dataset(
        {"raw": ("event", y)}, coords={"energy": ("event", energy, {"units": "eV"})}
    )
    if monitor is not None:
        m = _vector(monitor, len(y), "monitor")
        out["monitor"] = ("event", m)
        y = _ratio(y, m)
    out["yield"] = ("event", y)
    if reference is not None:
        if isinstance(reference, tuple):
            y = reference_normalize(energy, y, *reference)
        else:
            y = _ratio(y, _vector(reference, len(y), "reference"))
        out["normalized"] = ("event", y)
    if display_scale is not None:
        if display_scale not in ("max", "minmax"):
            raise ValueError("display_scale must be max or minmax")
        finite = np.isfinite(y)
        scaled = y.copy()
        if finite.any():
            if display_scale == "minmax":
                scaled -= y[finite].min()
            scaled = _ratio(scaled, scaled[finite].max())
        out["display"] = ("event", scaled)
        out.attrs["display_scale"] = display_scale
    return out


def detector_roi(images, region, *, statistic="sum"):
    """Detector-space half-open (row_start,row_stop,col_start,col_stop), no rotation."""
    ys, xs = _roi_slices(images.shape[-2:], region)
    data = np.asarray(images[..., ys, xs], float)
    if statistic == "sum":
        return data.sum(axis=(-2, -1))
    if statistic == "mean":
        return data.mean(axis=(-2, -1))
    if statistic == "max_column_sum":
        return data.sum(axis=-2).max(axis=-1)
    raise ValueError("unknown ROI statistic")


def detector_linecut(
    images, *, column, width=1, statistic="sum", transpose=False, flip_rows=False
):
    """I(row) from a vertical band; supports leading frame dimensions without changing input."""
    if transpose:
        images = np.swapaxes(images, -2, -1)
    if flip_rows:
        images = images[..., ::-1, :]
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError("width must be a positive number of columns")
    if (
        isinstance(column, bool)
        or not isinstance(column, (int, np.integer))
        or not 0 <= column < images.shape[-1]
    ):
        raise ValueError("column must be a pixel index within the oriented image")
    start = int(column) - width // 2
    columns = slice(max(0, start), min(images.shape[-1], start + width))
    data = np.ma.masked_invalid(np.ma.asarray(images[..., columns], dtype=float))
    data = np.ma.masked_less(data, 0.0)
    if statistic == "sum":
        return data.sum(axis=-1).filled(np.nan)
    if statistic == "mean":
        return data.mean(axis=-1).filled(np.nan)
    raise ValueError("linecut statistic must be sum or mean")


def pixel_rows_to_q(
    rows,
    *,
    direct_row,
    pixel_mm,
    distance_mm,
    energy_ev,
    detector_angle_deg=0.0,
    row_sign=-1,
):
    """Signed scattering q from a detector row linecut; not the sample incidence angle."""
    if (
        not np.all(
            np.isfinite(
                [direct_row, pixel_mm, distance_mm, energy_ev, detector_angle_deg]
            )
        )
        or min(pixel_mm, distance_mm, energy_ev) <= 0
        or row_sign not in (-1, 1)
    ):
        raise ValueError("invalid linecut geometry")
    two_theta = np.deg2rad(detector_angle_deg) + np.arctan2(
        row_sign * (np.asarray(rows) - direct_row) * pixel_mm, distance_mm
    )
    return 4 * np.pi * energy_ev / HC_EV_NM * np.sin(two_theta / 2)


def _roi_slices(shape, region):
    r0, r1, c0, c1 = region
    if not all(isinstance(v, (int, np.integer)) for v in region) or not (
        0 <= r0 < r1 <= shape[0] and 0 <= c0 < c1 <= shape[1]
    ):
        raise ValueError(f"ROI {region} outside detector shape {shape}")
    return slice(r0, r1), slice(c0, c1)
