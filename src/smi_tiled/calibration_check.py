"""Independent WAXS geometry checks using known rings and held-out observations."""

from dataclasses import replace
import json

import numpy as np
import xarray as xr
from scipy.optimize import least_squares

from .integrator import MultiPanelArcDetector


def check_waxs_standard(
    calibration,
    *,
    rotated_shape,
    rows,
    columns,
    arc_deg,
    known_q,
    sigma_q,
    held_out,
    fit=(),
):
    """Predict q at observed standard-ring centroids. q and 1σ errors in nm⁻¹.

    Coordinates are in the calibrated *rotated* detector view, not TIFF row/col.
    Fractional centroids are bilinearly interpolated from pixel-center q values.
    Fit only named parameters on training data. No target is inferred from a
    legacy reducer. Supply externally known energies/spacings and centroid plus
    calibration uncertainties; this function does not estimate those inputs.
    """
    r, c, arc, q, sigma = [
        np.asarray(v, dtype=float) for v in (rows, columns, arc_deg, known_q, sigma_q)
    ]
    hold = np.asarray(held_out)
    if (
        r.ndim != 1
        or not r.size
        or any(v.shape != r.shape for v in (c, arc, q, sigma, hold))
    ):
        raise ValueError("standard observations must be same-length vectors")
    if (
        hold.dtype != bool
        or not np.all(np.isfinite([r, c, arc, q, sigma]))
        or np.any(sigma <= 0)
        or np.any(q <= 0)
    ):
        raise ValueError(
            "require finite observations, positive q/errors and a boolean held_out mask"
        )
    ny, nx = rotated_shape
    if np.any((r < 0) | (r > ny - 1) | (c < 0) | (c > nx - 1)):
        raise ValueError("centroid outside detector")
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    r1, c1 = np.ceil(r).astype(int), np.ceil(c).astype(int)
    dr, dc = r - r0, c - c0
    panel_index = np.full(q.shape, -1, dtype=int)
    for i, panel in enumerate(calibration.make_panel_specs()):
        start, stop, _ = panel.image_cols.indices(nx)
        panel_index[(c0 >= start) & (c1 < stop)] = i
    if (panel_index < 0).any():
        raise ValueError("centroid lies in a gap or spans two panel calibrations")

    def predict(cal, with_gradient=False):
        predicted = np.empty_like(q)
        gradient = np.empty_like(q)
        for angle in np.unique(arc):
            detector = MultiPanelArcDetector(
                rotated_shape,
                cal.make_panel_specs(),
                cal.wavelength_nm,
                cal.pixel_size_mm,
                cal.sample_distance_mm,
                cal.beam_center_at_angle(angle),
                cal.theta_zero_deg,
                cal.sample_offset_x_mm,
                cal.sample_offset_z_mm,
            )
            values = detector.qmap(angle).qabs.values
            which = arc == angle
            interp = (1 - dr[which]) * (
                (1 - dc[which]) * values[r0[which], c0[which]]
                + dc[which] * values[r0[which], c1[which]]
            ) + dr[which] * (
                (1 - dc[which]) * values[r1[which], c0[which]]
                + dc[which] * values[r1[which], c1[which]]
            )
            predicted[which] = interp
            if with_gradient:
                # Local normal-to-ring distance in pixels, first-order only.
                slope = np.hypot(*np.gradient(values))
                gradient[which] = slope[
                    np.rint(r[which]).astype(int), np.rint(c[which]).astype(int)
                ]
        if not np.all(np.isfinite(predicted)):
            raise ValueError("centroid not within a calibrated panel")
        return (predicted, gradient) if with_gradient else predicted

    allowed = {
        "sample_distance_mm",
        "beam_center_row",
        "beam_center_col",
        "sample_offset_x_mm",
        "sample_offset_z_mm",
        "theta_zero_deg",
    }
    baseline = predict(calibration)
    fit = tuple(fit)
    if len(set(fit)) != len(fit) or set(fit) - allowed:
        raise ValueError("unsupported or duplicate calibration parameter")
    if fit:
        if not hold.any() or (~hold).sum() <= len(fit):
            raise ValueError(
                "reserve independent observations and enough training data"
            )

        def residual(params):
            trial = replace(calibration, **dict(zip(fit, params)))
            return ((predict(trial) - q) / sigma)[~hold]

        lower = [
            np.finfo(float).eps if name == "sample_distance_mm" else -np.inf
            for name in fit
        ]
        solution = least_squares(
            residual,
            [getattr(calibration, k) for k in fit],
            bounds=(lower, np.inf),
            x_scale="jac",
        )
        singular = np.linalg.svd(solution.jac, compute_uv=False)
        if not solution.success or singular[-1] <= singular[0] * 1e-8:
            raise ValueError("fit failed or calibration parameters not identifiable")
        calibration = replace(calibration, **dict(zip(fit, solution.x)))
    final, slope = predict(calibration, with_gradient=True)
    pixel_residual = np.divide(
        final - q,
        slope,
        out=np.full_like(q, np.nan),
        where=np.isfinite(slope) & (slope > 0),
    )
    result = xr.Dataset(
        {
            k: ("observation", v)
            for k, v in dict(
                row=r,
                column=c,
                arc_deg=arc,
                panel=panel_index,
                known_q=q,
                sigma_q=sigma,
                before=baseline,
                predicted_q=final,
                residual=final - q,
                residual_pixels=pixel_residual,
                standardized=(final - q) / sigma,
                held_out=hold,
            ).items()
        },
        attrs={
            "q_units": "nm^-1",
            "center_reference": calibration.center_reference,
            "fitted": json.dumps(list(fit)),
        },
    )
    return calibration, result
