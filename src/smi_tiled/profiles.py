"""Reductions of calibrated scattering maps. Coordinates in nm⁻¹ and degrees."""

from __future__ import annotations

import numpy as np
import xarray as xr


def _edges(values, name):
    edges = np.asarray(values, dtype=float)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError(f"{name} must be finite, increasing bin edges")
    return edges


def _angular_band(chi, interval):
    lo, hi = interval
    if not np.isfinite([lo, hi]).all() or abs(hi - lo) > 360:
        raise ValueError("azimuth interval must span at most 360 degrees")
    if abs(hi - lo) == 360:
        return np.ones(chi.shape, dtype=bool)
    return (chi - lo) % 360 <= (hi - lo) % 360


def scattering_cake(
    data, q_edges, chi_edges, *, weighting="counts", azimuth=(-180.0, 180.0)
):
    """Rebin one (qxy,qz) or (q,chi) map by bin centers. Empty cells remain NaN.

    GI chi = atan2(qxy,qz). `weighting='bins'` averages occupied map cells
    equally; 'counts' weights by their detector contributions. For wrapped
    sectors specify e.g. azimuth=(160,-160). Input is a detector or merged map.
    """
    qe, ce = _edges(q_edges, "q"), _edges(chi_edges, "chi")
    if ce[-1] - ce[0] > 360 or weighting not in ("counts", "bins"):
        raise ValueError("invalid chi edges or weighting (counts or bins)")
    dims = set(data.intensity.dims)
    if dims == {"qxy", "qz"}:
        image = data.intensity.transpose("qxy", "qz")
        x, z = np.meshgrid(image.qxy.values, image.qz.values, indexing="ij")
        q, chi = np.hypot(x, z), np.degrees(np.arctan2(x, z))
    elif dims == {"q", "chi"}:
        image = data.intensity.transpose("q", "chi")
        q, chi = np.meshgrid(image.q.values, image.chi.values, indexing="ij")
    else:
        raise ValueError("select one calibrated qxy/qz or q/chi map")
    value = image.values
    if "counts" in data:
        counts = data.counts.transpose(*image.dims).values
    elif weighting == "bins":
        counts = np.ones_like(value)
    else:
        raise ValueError("counts weighting requires a counts variable")
    keep = (
        np.isfinite(value)
        & np.isfinite(counts)
        & (counts > 0)
        & _angular_band(chi, azimuth)
    )
    chi = (chi[keep] - ce[0]) % 360 + ce[0]
    w = counts[keep] if weighting == "counts" else np.ones(chi.size)
    args = (q[keep], chi, (qe, ce))
    support = np.histogram2d(*args, weights=w)[0]
    signal = np.histogram2d(*args, weights=value[keep] * w)[0]
    mean = np.divide(
        signal, support, out=np.full_like(signal, np.nan), where=support > 0
    )
    return xr.Dataset(
        {"intensity": (("q", "chi"), mean), "weight": (("q", "chi"), support)},
        coords={
            "q": ("q", (qe[1:] + qe[:-1]) / 2, {"units": "nm^-1"}),
            "chi": ("chi", (ce[1:] + ce[:-1]) / 2, {"units": "degree"}),
        },
        attrs={
            "weighting": weighting,
            "azimuth_deg": list(azimuth),
            "method": "bin centers",
        },
    )


def radial_sector(
    data,
    q_edges,
    *,
    azimuth=(-180.0, 180.0),
    weighting="counts",
    reference_wavelength_nm=None,
):
    """Return sector I(q) and support; optional equivalent 2θ at a named wavelength."""
    result = scattering_cake(
        data, q_edges, [-180.0, 180.0], weighting=weighting, azimuth=azimuth
    ).isel(chi=0, drop=True)
    if reference_wavelength_nm is not None:
        if not np.isfinite(reference_wavelength_nm) or reference_wavelength_nm <= 0:
            raise ValueError("reference wavelength must be positive")
        sine = result.q.values * reference_wavelength_nm / (4 * np.pi)
        result["two_theta"] = (
            "q",
            2 * np.degrees(np.arcsin(np.where(abs(sine) <= 1, sine, np.nan))),
            {"units": "degree", "reference_wavelength_nm": reference_wavelength_nm},
        )
    return result


def azimuthal_profile(data, chi_edges, *, q_range, weighting="counts"):
    """Return I(chi) and support within a specified radial interval (nm⁻¹)."""
    if len(q_range) != 2:
        raise ValueError("q_range requires exactly two limits")
    return scattering_cake(data, q_range, chi_edges, weighting=weighting).isel(
        q=0, drop=True
    )


def stitch_maps(
    intensity, counts, *, normalize=False, min_overlap=32, scale_method="ratio_of_sums"
):
    """Combine arrays (frame, x, y); optionally fit relative exposure gains in overlap.

    Gain is relative to exposure zero; divide intensities by gain. Estimate
    each log gain difference from the ratio of integrated positive overlap
    intensities, or the median log ratio (scale_method='median_log'). Fit all
    connected pairs, weighted by number of common pixels. Invalid pixels
    do not contribute; negative valid intensities remain in the final map.
    """
    intensity, counts = xr.align(intensity, counts, join="exact")
    intensity = intensity.transpose("frame", ...)
    counts = counts.transpose(*intensity.dims)
    a, n = intensity.values, counts.values
    if a.ndim != 3 or len(a) == 0 or min_overlap < 1:
        raise ValueError(
            "expected nonempty (frame, x, y) maps and positive minimum overlap"
        )
    valid = np.isfinite(a) & np.isfinite(n) & (n > 0)
    if scale_method not in ("ratio_of_sums", "median_log"):
        raise ValueError("unknown overlap scale method")
    gains = np.ones(len(a))
    pairs, targets, weights, scatter = [], [], [], []
    if normalize and len(a) > 1:
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                common = valid[i] & valid[j] & (a[i] > 0) & (a[j] > 0)
                if common.sum() < min_overlap:
                    continue
                ratios = np.log(a[j, common]) - np.log(a[i, common])
                target = (
                    np.log(a[j, common].sum() / a[i, common].sum())
                    if scale_method == "ratio_of_sums"
                    else np.median(ratios)
                )
                pairs.append((i, j))
                targets.append(target)
                weights.append(ratios.size)
                scatter.append(np.median(np.abs(ratios - np.median(ratios))))
        eq = np.zeros((len(pairs), len(a)))
        for row, (i, j) in enumerate(pairs):
            eq[row, i], eq[row, j] = -1, 1
        w = np.sqrt(weights)
        fit, _, rank, _ = np.linalg.lstsq(
            eq[:, 1:] * w[:, None], np.asarray(targets) * w, rcond=None
        )
        if rank != len(a) - 1:
            raise ValueError(
                "insufficient connected positive overlap to estimate exposure scales"
            )
        gains[1:] = np.exp(fit)
    n = np.where(valid, n, 0.0)
    total = n.sum(axis=0)
    signal = (np.where(valid, a, 0.0) * n / gains[:, None, None]).sum(axis=0)
    dims = intensity.dims[1:]
    result = xr.Dataset(
        {
            "intensity": (
                dims,
                np.divide(
                    signal, total, out=np.full_like(signal, np.nan), where=total > 0
                ),
            ),
            "counts": (dims, total),
            "gain": ("frame", gains),
        },
        coords=intensity.coords,
        attrs={
            "normalized": int(normalize),
            "anchor_frame": 0,
            "minimum_overlap": min_overlap,
            "scale_method": scale_method,
        },
    )
    if pairs:
        result["overlap_i"] = ("pair", [i for i, j in pairs])
        result["overlap_j"] = ("pair", [j for i, j in pairs])
        result["overlap_bins"] = ("pair", weights)
        result["log_ratio_mad"] = ("pair", scatter)
        result["log_ratio_residual"] = ("pair", eq @ np.log(gains) - targets)
    return result


def subtract_background(sample, background, *, scale=None, region=None):
    """Subtract a measured background, optionally normalized by sums in a boolean ROI."""
    sample, background = np.asarray(sample, float), np.asarray(background, float)
    if sample.shape != background.shape:
        raise ValueError("sample and background shapes must match")
    if scale is None:
        if region is None or np.shape(region) != sample.shape:
            raise ValueError(
                "supply scale or an explicit same-shape normalization region"
            )
        use = np.asarray(region, bool) & np.isfinite(sample) & np.isfinite(background)
        denom = background[use].sum()
        if denom == 0:
            raise ValueError("zero background in normalization region")
        scale = sample[use].sum() / denom
    if not np.isfinite(scale):
        raise ValueError("invalid background scale")
    return sample - scale * background, float(scale)


def fit_energy_profiles(
    q,
    intensity,
    energy_ev,
    peaks,
    *,
    background_range=None,
    background_fraction=1.0,
    flank_fraction=0.0,
):
    """Windowed Gaussian/Lorentzian fits vs energy with optional fluorescence and flank backgrounds.

    Peaks are PeakDef instances or equivalent dictionaries; ranges are nm⁻¹.
    Background and edited profiles are separate products. Flank subtraction
    joins the means of the first/last two observations in the named peak window.
    """
    from .derived.peakfit import PeakDef, fit_peak_across_frames

    q = np.asarray(q, float)
    samples = np.atleast_2d(np.asarray(intensity, float))
    energy = np.atleast_1d(energy_ev)
    if (
        samples.shape != (energy.size, q.size)
        or not np.isfinite(q).all()
        or np.any(np.diff(q) <= 0)
    ):
        raise ValueError("need ordered q and one profile per energy")
    if not np.all(np.isfinite(energy) & (energy > 0)):
        raise ValueError("invalid energy in eV")
    bg = np.zeros(energy.size)
    if background_range is not None:
        lo, hi = background_range
        inside = (q >= lo) & (q <= hi)
        if not inside.any():
            raise ValueError("no bins in background_range")
        bg = np.nanmean(samples[:, inside], axis=1)
    values = samples - background_fraction * bg[:, None]
    fits = []
    names = []
    for spec in peaks:
        peak = PeakDef(**spec) if isinstance(spec, dict) else spec
        if peak.q_min >= peak.q_max or peak.model not in ("lorentzian", "gaussian"):
            raise ValueError("invalid peak model/window")
        if peak.name in names:
            raise ValueError("peak names must be distinct")
        names.append(peak.name)
        data = values
        inside = np.flatnonzero((q >= peak.q_min) & (q <= peak.q_max))
        if flank_fraction:
            if len(inside) < 4:
                raise ValueError("at least four bins required for flank background")
            left, right = inside[:2], inside[-2:]
            low, high = (
                np.nanmean(values[:, left], axis=1),
                np.nanmean(values[:, right], axis=1),
            )
            slope = (high - low) / (q[right].mean() - q[left].mean())
            data = values - flank_fraction * (
                low[:, None] + slope[:, None] * (q - q[left].mean())
            )
        fitted = fit_peak_across_frames(q, data, peak, diagnostics=True)
        note = fitted.pop("note", "")
        ds = xr.Dataset({k: ("event", v) for k, v in fitted.items()})
        ds["note"] = note
        ds["q_min"] = peak.q_min
        ds["q_max"] = peak.q_max
        ds["model"] = peak.model
        fits.append(ds)
    if not fits:
        raise ValueError("provide at least one peak window")
    result = xr.concat(fits, dim=xr.IndexVariable("peak", names))
    result = result.assign_coords(
        energy_ev=("event", energy), q=("q", q, {"units": "nm^-1"})
    )
    result["background"] = ("event", bg)
    result["corrected"] = (("event", "q"), values)
    result.attrs.update(
        background_fraction=background_fraction, flank_fraction=flank_fraction
    )
    if background_range is not None:
        result.attrs["background_range_nm_inv"] = list(background_range)
    return result
