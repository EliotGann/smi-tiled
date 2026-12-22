"""Run-level SMI analysis. Each entry accepts a selected Tiled run or a UID."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import wraps, lru_cache
import json
import hashlib
import re
from pathlib import Path
import time

import numpy as np
import xarray as xr

from . import loader as L
from .cdsaxs import diffraction_orders, direct_beam_center, fit_rotation_zero
from .defaults import resolve_mask_path
from .integrator import (
    WAXSCalibration,
    _gi_lab_map,
    _waxs_cache_key,
    _histogram2d_pixel_split,
    _SplitBinPlan,
    rotate_image_and_mask,
    lab_to_sample_frame,
    make_waxs_mask_callable,
    make_saxs_mask_from_spec,
    reduce_smi_combined,
)
from .profiles import stitch_maps, radial_sector
from .spectroscopy import (
    reflectivity,
    absorption_spectrum,
    reference_normalize,
    _roi_slices,
)


def _run(selected, catalog=None):
    if isinstance(selected, (int, np.integer)):
        return _scans(catalog, [int(selected)])[int(selected)]
    if not isinstance(selected, str):
        return selected
    if catalog is not None:
        return catalog[selected]
    raise ValueError("a catalog is required to resolve a UID")


def _scans(catalog, ids):
    from tiled.queries import In

    found = {}
    unique = list(dict.fromkeys(ids))
    for first in range(0, len(unique), 32):
        if first:
            time.sleep(0.1)
        batch = unique[first : first + 32]
        for _, run in catalog.search(In("scan_id", batch)).items()[: len(batch) + 1]:
            scan = run.metadata["start"]["scan_id"]
            if scan in found:
                raise ValueError(f"ambiguous scan ID {scan}; use a UID instead")
            found[scan] = run
    if set(found) != set(unique):
        raise ValueError(
            f"missing requested scan IDs: {sorted(set(unique) - set(found))}"
        )
    return found


def _with_catalog(function):
    """One owned client per call with bare UIDs; leave caller-owned clients open."""

    @wraps(function)
    def wrapped(*args, catalog=None, **options):
        selected = args[0] if args else options.get("run", options.get("runs"))
        selections = (
            list(selected) if isinstance(selected, (list, tuple)) else [selected]
        )
        reference = options.get("reference_run")
        selections.extend(reference if isinstance(reference, list) else [reference])
        selections.extend(
            spec.get("run") for spec in (options.get("backgrounds") or {}).values()
        )
        needs_client = any(
            isinstance(v[0] if isinstance(v, tuple) else v, (str, int, np.integer))
            for v in selections
        )
        if catalog is not None or not needs_client:
            return function(*args, catalog=catalog, **options)
        # If a selected run came with an authenticated context, resolve any
        # reference UID there rather than creating another login.
        for item in selections:
            node = item[0] if isinstance(item, tuple) else item
            if hasattr(node, "context") and getattr(node, "path_parts", None):
                from tiled.client.constructors import from_context

                parent = from_context(
                    node.context,
                    node_path_parts=list(node.path_parts)[:-1],
                    remember_me=False,
                )
                return function(*args, catalog=parent, **options)
        from tiled.client import from_uri

        root = from_uri(L.DEFAULT_TILED_URI, timeout=30.0)
        try:
            return function(*args, catalog=root["smi/raw"], **options)
        finally:
            root.context.close()

    return wrapped


def _column(run, name):
    node = L._get_primary_field_node(run, name)
    if len(node.shape) != 1:
        raise ValueError(f"{name} must be a scalar field (one value per event)")
    values = np.asarray(node.read() if hasattr(node, "read") else node)
    return L._apply_primary_sort(values, run)


def _energy(run, value=None, field="energy_energy"):
    if value is not None:
        return value, "override"
    try:
        return _column(run, field), f"primary/{field}"
    except KeyError:
        pass
    start = run.metadata["start"]
    atten = start.get("beamline_attenuators") or {}
    if start.get("energy_ev") is not None:
        return float(start["energy_ev"]), "start/energy_ev"
    if start.get("energy_kev") is not None:
        return 1000 * float(start["energy_kev"]), "start/energy_kev"
    if atten.get("energy_eV") is not None:
        return float(atten["energy_eV"]), "start/beamline_attenuators/energy_eV"
    baseline = L._baseline_scalar(run, field)
    if baseline is not None:
        return float(baseline), f"baseline/{field}"
    parsed = L.parse_sample_name_geometry(start.get("sample_name", "")).get(
        "energy_kev"
    )
    if parsed is not None:
        return 1000 * parsed, "sample_name"
    raise ValueError("cannot determine photon energy; supply energy_ev")


def _provenance(ds, run, technique, **params):
    start = run.metadata["start"]
    from . import __version__

    ds.attrs.update(
        uid=start["uid"],
        data_session=start.get("data_session") or "",
        scan_id=start.get("scan_id", -1),
        technique=technique,
        schema="smi_tiled.analysis.v1",
        smi_tiled_version=__version__,
        parameters=json.dumps(
            params, sort_keys=True, default=lambda v: np.asarray(v).tolist()
        ),
    )
    return ds


def _select(value, frames):
    a = np.asarray(value)
    return a.item() if a.size == 1 else a[frames]


def _selection(frames):
    if frames is None:
        return slice(None)
    if not isinstance(frames, slice) or (frames.step is not None and frames.step != 1):
        raise ValueError("frames must be a contiguous forward slice")
    return frames


def _image_strips(run, field, region, frames, *, strip=False):
    """Slice at the server. Average exposures before ROI integration."""
    node = L._get_primary_field_node(run, field)
    shape = node.shape
    if len(shape) not in (3, 4):
        raise ValueError(f"unsupported image shape: {shape}")
    ys, xs = _roi_slices(shape[-2:], region)
    start, stop, _ = frames.indices(shape[0])
    out = []
    if start >= stop:
        raise ValueError("no frames selected")
    block = max(
        1,
        min(
            16,
            16
            * 1024**2
            // max(
                1,
                (ys.stop - ys.start)
                * (xs.stop - xs.start)
                * np.dtype(node.dtype).itemsize
                * (shape[1] if len(shape) == 4 else 1),
            ),
        ),
    )
    for first in range(start, stop, block):
        if first != start:
            time.sleep(0.1)
        idx = (
            (slice(first, min(first + block, stop)),)
            + ((slice(None),) if len(shape) == 4 else ())
            + (ys, xs)
        )
        raw = np.asarray(node.read(slice=idx), float)
        if raw.ndim == 4:
            raw = np.nanmean(raw, axis=1)
        out.append(raw.sum(axis=-2) if strip else raw.sum(axis=(-2, -1)))
    return np.concatenate(out)


@_with_catalog
def reduce_xrr(
    run,
    *,
    catalog=None,
    roi_field=None,
    angle_field="incident_angle",
    attenuation_field="attenuation_attenuation_factor",
    energy_ev=None,
    direct_beam=None,
    fit_crossovers=True,
    window_points=3,
    reference_level=None,
    frames=None,
    roi=None,
    image_field=L.SAXS_IMAGE_FIELD,
    bdm_reference=None,
):
    if isinstance(run, (list, tuple)):
        parts = [
            reduce_xrr(
                item,
                catalog=catalog,
                roi_field=roi_field,
                angle_field=angle_field,
                attenuation_field=attenuation_field,
                energy_ev=energy_ev,
                direct_beam=direct_beam,
                fit_crossovers=False,
                frames=frames,
                roi=roi,
                image_field=image_field,
            )
            for item in run
        ]
        if not parts:
            raise ValueError("empty XRR scan series")
        observations = xr.concat(parts, dim="event")
        a = observations.attenuation.values
        result = reflectivity(
            observations.alpha.values,
            observations.raw.values,
            attenuation=a,
            energy_ev=observations.energy.values,
            direct_beam=observations.get("direct_beam"),
            fit_crossovers=fit_crossovers and np.unique(a).size > 1,
            window_points=window_points,
            reference_level=reference_level,
        )
        if bdm_reference is not None:
            result["bdm_normalized"] = (
                "event",
                reference_normalize(
                    result.alpha.values, result.corrected.values, *bdm_reference
                ),
            )
        return _series_provenance(result, parts)
    run = _run(run, catalog)
    frames = _selection(frames)
    start = run.metadata["start"]
    if roi is not None and roi_field is not None:
        raise ValueError("choose either ROI pixels or a recorded ROI field")
    if roi_field is None and roi is None:
        candidates = []
        for field in ("pil2M_stats1_total", "pil900KW_stats1_total"):
            try:
                L._get_primary_field_node(run, field)
            except KeyError:
                continue
            candidates.append(field)
        if len(candidates) != 1:
            candidates = [
                f for f in candidates if f.split("_")[0] in start.get("detectors", [])
            ]
        if len(candidates) != 1:
            raise ValueError(
                "select roi_field: cannot identify one recorded detector ROI"
            )
        roi_field = candidates[0]
    energy, src = _energy(run, energy_ev)
    y = (
        _column(run, roi_field)[frames]
        if roi is None
        else _image_strips(run, image_field, roi, frames)
    )
    a = (
        _column(run, attenuation_field)[frames]
        if attenuation_field is not None
        else 1.0
    )
    monitor = (
        _column(run, direct_beam)[frames]
        if isinstance(direct_beam, str)
        else _select(direct_beam, frames)
        if direct_beam is not None
        else None
    )
    result = reflectivity(
        _column(run, angle_field)[frames],
        y,
        attenuation=a,
        energy_ev=_select(energy, frames),
        direct_beam=monitor,
        fit_crossovers=fit_crossovers and np.unique(a).size > 1,
        window_points=window_points,
        reference_level=reference_level,
    )
    if bdm_reference is not None:
        result["bdm_normalized"] = (
            "event",
            reference_normalize(
                result.alpha.values, result.corrected.values, *bdm_reference
            ),
        )
    return _provenance(
        result,
        run,
        "xrr",
        roi_field=roi_field,
        roi=roi,
        image_field=image_field,
        angle_field=angle_field,
        energy_source=src,
        attenuation_field=attenuation_field,
        direct_beam=direct_beam,
        fit_crossovers=fit_crossovers,
        selection=[frames.start, frames.stop],
        window_points=window_points,
        reference_level=reference_level,
    )


@_with_catalog
def reduce_nexafs(
    run,
    *,
    catalog=None,
    field=None,
    roi=None,
    image_field=L.WAXS_IMAGE_FIELD,
    monitor=None,
    reference=None,
    reference_run=None,
    energy_ev=None,
    energy_field="energy_energy",
    display_scale=None,
    frames=None,
):
    if isinstance(run, (list, tuple)):
        parts = [
            reduce_nexafs(
                item,
                catalog=catalog,
                field=field,
                roi=roi,
                image_field=image_field,
                monitor=monitor,
                energy_ev=energy_ev,
                energy_field=energy_field,
                frames=frames,
            )
            for item in run
        ]
        if not parts:
            raise ValueError("empty NEXAFS series")
        if reference_run is not None:
            if reference is not None:
                raise ValueError("choose either reference or reference_run")
            rd = reduce_nexafs(
                reference_run,
                catalog=catalog,
                field=field,
                roi=roi,
                image_field=image_field,
                monitor=monitor,
                energy_field=energy_field,
            )
            reference = (rd.energy.values, rd["yield"].values)
        observations = xr.concat(parts, dim="event")
        result = absorption_spectrum(
            observations.energy.values,
            observations.raw.values,
            monitor=observations.get("monitor"),
            reference=reference,
            display_scale=display_scale,
        )
        return _series_provenance(result, parts)
    run = _run(run, catalog)
    frames = _selection(frames)
    if field is None and roi is None:
        recipe = run.metadata["start"].get("analysis_parameters", {})
        field, roi = recipe.get("yield_field"), recipe.get("roi")
    if (field is None) == (roi is None):
        raise ValueError("select one recorded yield field or detector roi")
    signal = (
        _column(run, field)[frames]
        if field
        else _image_strips(run, image_field, roi, frames)
    )
    energy, src = _energy(run, energy_ev, energy_field)
    m = (
        _column(run, monitor)[frames]
        if isinstance(monitor, str)
        else _select(monitor, frames)
        if monitor is not None
        else None
    )
    reference_uid = None
    if reference_run is not None:
        if reference is not None:
            raise ValueError("choose either reference or reference_run")
        ref_ds = reduce_nexafs(
            reference_run,
            catalog=catalog,
            field=field,
            roi=roi,
            image_field=image_field,
            monitor=monitor,
            energy_field=energy_field,
        )
        reference = (ref_ds.energy.values, ref_ds["yield"].values)
        reference_uid = ref_ds.attrs.get("uid", ref_ds.attrs.get("source_parameters"))
    ds = absorption_spectrum(
        _select(energy, frames),
        signal,
        monitor=m,
        reference=reference,
        display_scale=display_scale,
    )
    return _provenance(
        ds,
        run,
        "nexafs",
        field=field,
        roi=roi,
        image_field=image_field,
        energy_source=src,
        monitor=monitor
        if isinstance(monitor, str)
        else "provided"
        if m is not None
        else None,
        reference_uid=reference_uid,
        selection=[frames.start, frames.stop],
    )


@_with_catalog
def reduce_cdsaxs(
    run,
    *,
    catalog=None,
    pitch_nm=None,
    phi_field=None,
    phi_deg=None,
    frames=None,
    half_width=5,
    center_row=None,
    center_col=None,
    distance_mm=None,
    energy_ev=None,
    direct_beam_image=None,
    direct_beam_region=None,
    alignment_order=None,
    **fit_options,
):
    run = _run(run, catalog)
    frames = _selection(frames)
    start = run.metadata["start"]
    recipe = start.get("analysis_parameters", {})
    pitch_nm = pitch_nm if pitch_nm is not None else recipe.get("pitch_nm")
    if pitch_nm is None:
        raise ValueError("pitch_nm is required for diffraction-order assignment")
    geo = L.resolve_saxs_geometry(run)
    if direct_beam_image is not None:
        if center_row is not None or center_col is not None:
            raise ValueError("choose measured beam or explicit center")
        center_row, center_col = direct_beam_center(
            direct_beam_image, region=direct_beam_region
        )
    row = geo.beam_center_row_px if center_row is None else center_row
    field = L.SAXS_IMAGE_FIELD
    node = L._get_primary_field_node(run, field)
    region = (int(row) - half_width, int(row) + half_width, 0, node.shape[-1])
    strips = _image_strips(run, field, region, frames, strip=True)
    if phi_deg is None:
        if phi_field is None:
            phi_field = recipe.get("phi_field", "stage_phi")
        try:
            phi_deg = _column(run, phi_field)
        except KeyError as exc:
            names = L._read_target_file_name_raw(run) or [start.get("sample_name", "")]
            matches = [
                re.search(r"(?:_phi|_num\d+_)([+-]?\d+(?:\.\d+)?)deg(?:_|$)", s, re.I)
                for s in names
            ]
            if not all(matches):
                raise ValueError("supply phi_deg or the measured phi_field") from exc
            phi_deg = np.array([float(m[1]) for m in matches])
            phi_field = "encoded sample rotation"
            if phi_deg.size == 1:
                phi_deg = phi_deg.item()
    energy, src = _energy(run, energy_ev)
    phi = _select(phi_deg, frames)
    resolved = dict(
        pitch_nm=pitch_nm,
        energy_ev=_select(energy, frames),
        center_col=geo.beam_center_col_px if center_col is None else center_col,
        distance_mm=geo.dist_m * 1000 if distance_mm is None else distance_mm,
        pixel_mm=geo.pixel2_m * 1000,
        **fit_options,
    )
    ds = diffraction_orders(strips, phi, **resolved)
    if alignment_order is not None:
        if resolved.get("phi_offset_deg", 0.0) != 0:
            raise ValueError("choose automatic or manual phi offset")
        offset, slope = fit_rotation_zero(
            ds.phi_deg.values, ds.center.sel(order=alignment_order).values
        )
        ds = diffraction_orders(strips, phi, **dict(resolved, phi_offset_deg=offset))
        ds.attrs.update(alignment_order=alignment_order, alignment_slope=slope)
    return _provenance(
        ds,
        run,
        "cdsaxs",
        phi_field=phi_field,
        strip_region=region,
        energy_source=src,
        selection=[frames.start, frames.stop],
        half_window=fit_options.get("half_window", 7),
    )


@dataclass
class GIExposure:
    """One explicitly selected image and its geometry. Mask is True for valid rotated pixels."""

    image: xr.DataArray
    calibration: WAXSCalibration
    arc_deg: float
    incidence_deg: float
    mask: np.ndarray | None = None
    uid: str = ""
    frame: int = 0
    detector: str = "waxs"


def integrate_gi_group(
    exposures,
    *,
    n_qxy=500,
    n_qz=500,
    pixel_splitting=1,
    normalize=False,
    min_overlap=32,
    scale_method="ratio_of_sums",
    grid_edges=None,
    q_edges=None,
    azimuth=(-180.0, 180.0),
    per_frame=False,
    keep_frames=True,
):
    """Reduce a deliberately grouped set on one grid; do not infer groups from file order."""
    exposures = list(exposures)
    if not exposures:
        raise ValueError("empty GI group")
    if not isinstance(pixel_splitting, (int, np.integer)) or pixel_splitting < 1:
        raise ValueError("pixel_splitting must be a positive integer")
    for exp in exposures:
        if (
            exp.image.ndim != 2
            or not np.isfinite(
                [
                    exp.incidence_deg,
                    exp.arc_deg,
                    exp.calibration.energy_kev,
                    exp.calibration.sample_distance_mm,
                ]
            ).all()
        ):
            raise ValueError("GI exposure requires one image and finite geometry")
        if (
            min(
                exp.calibration.energy_kev,
                exp.calibration.pixel_size_mm,
                exp.calibration.sample_distance_mm,
            )
            <= 0
        ):
            raise ValueError("energy, pixel size and sample distance must be positive")
        rotated = (
            exp.image.shape[::-1] if exp.calibration.rotation_k % 2 else exp.image.shape
        )
        if exp.mask is not None and (
            np.shape(exp.mask) != rotated or np.asarray(exp.mask).dtype != bool
        ):
            raise ValueError("GI mask must be boolean with the rotated detector shape")
    from .profiles import _edges

    keys = []
    representatives = {}
    for exp in exposures:
        shape = (
            exp.image.shape[::-1] if exp.calibration.rotation_k % 2 else exp.image.shape
        )
        key = (
            _waxs_cache_key(exp.calibration, shape, False, 0.0, 0.0),
            exp.arc_deg,
            exp.incidence_deg,
        )
        representatives[key] = (exp, shape)
        keys.append(key)

    @lru_cache(maxsize=2)
    def coordinates(key):
        exp, rot = representatives[key]
        lab = _gi_lab_map(
            exp.calibration, rot, exp.arc_deg, exp.calibration.energy_kev * 1000
        )
        x, y, z = lab_to_sample_frame(*lab, exp.incidence_deg)
        return np.sign(x) * np.hypot(x, y), z

    if grid_edges is None:
        limits = []
        for key in representatives:
            xy, z = coordinates(key)
            limits.append((np.nanmin(xy), np.nanmax(xy), np.nanmin(z), np.nanmax(z)))
        bounds = np.array(limits)
        grid_edges = (
            np.linspace(bounds[:, 0].min(), bounds[:, 1].max(), n_qxy + 1),
            np.linspace(bounds[:, 2].min(), bounds[:, 3].max(), n_qz + 1),
        )
    xe, ze = (_edges(v, "GI grid") for v in grid_edges)
    coords = {
        "qxy": ("qxy", (xe[1:] + xe[:-1]) / 2, {"units": "nm^-1"}),
        "qz": ("qz", (ze[1:] + ze[:-1]) / 2, {"units": "nm^-1"}),
    }
    dims = ("qxy", "qz")
    shape = (len(xe) - 1, len(ze) - 1)

    @lru_cache(maxsize=2)
    def center_plan(key):
        return _SplitBinPlan(*coordinates(key), xe, ze)

    if per_frame and normalize:
        raise ValueError("overlap normalization applies only to a stitched group")
    if per_frame and not keep_frames:
        raise ValueError("per_frame requires keep_frames")
    total = np.zeros(shape)
    weight = np.zeros(shape)
    if keep_frames or normalize:
        values = np.empty((len(keys), *shape))
        counts = np.empty_like(values)
    for i, (exp, key) in enumerate(zip(exposures, keys)):
        xy, z = coordinates(key)
        img, _ = rotate_image_and_mask(
            np.asarray(exp.image, float), k=exp.calibration.rotation_k
        )
        valid = np.isfinite(img) & np.isfinite(xy) & np.isfinite(z)
        if exp.mask is not None:
            valid &= exp.mask
        if pixel_splitting == 1:
            signal, n = center_plan(key).integrate_frame(img, valid)
        else:
            signal, n = _histogram2d_pixel_split(
                xy, z, img, valid, xe, ze, pixel_splitting
            )
        total += signal
        weight += n
        if keep_frames or normalize:
            counts[i] = n
            values[i] = np.divide(
                signal, n, out=np.full_like(signal, np.nan), where=n > 0
            )
    ds = xr.Dataset(coords=coords)
    if keep_frames or normalize:
        stack = xr.Dataset(
            {
                "intensity": (("frame", *dims), values),
                "counts": (("frame", *dims), counts),
            },
            coords=coords,
        )
    if normalize:
        ds = stitch_maps(
            stack.intensity,
            stack.counts,
            normalize=True,
            min_overlap=min_overlap,
            scale_method=scale_method,
        )
    elif not per_frame:
        ds["intensity"] = (
            dims,
            np.divide(total, weight, out=np.full_like(total, np.nan), where=weight > 0),
        )
        ds["counts"] = (dims, weight)
        ds["gain"] = ("frame", np.ones(len(keys)))
    if keep_frames:
        ds["frame_intensity"] = stack.intensity
        ds["frame_counts"] = stack.counts
    ds = ds.assign_coords(
        uid=("frame", [e.uid for e in exposures]),
        source_frame=("frame", [e.frame for e in exposures]),
        detector=("frame", [e.detector for e in exposures]),
        arc_deg=("frame", [e.arc_deg for e in exposures]),
        incidence_deg=("frame", [e.incidence_deg for e in exposures]),
        energy_ev=("frame", [e.calibration.energy_kev * 1000 for e in exposures]),
    )
    ds.attrs.update(
        geometry="grazing incidence",
        pixel_splitting=pixel_splitting,
        calibrations=json.dumps([asdict(e.calibration) for e in exposures]),
        schema="smi_tiled.gi.v2",
        mask_sha256=json.dumps(
            [
                hashlib.sha256(np.ascontiguousarray(e.mask)).hexdigest()
                if e.mask is not None
                else None
                for e in exposures
            ]
        ),
    )
    if q_edges is not None:
        if per_frame:
            spec = xr.concat(
                [
                    radial_sector(stack.isel(frame=i), q_edges, azimuth=azimuth)
                    for i in range(len(keys))
                ],
                dim="frame",
            )
        else:
            spec = radial_sector(ds, q_edges, azimuth=azimuth)
        ds["sector_I"] = spec.intensity
        ds["sector_weight"] = spec.weight
        ds.attrs["sector_azimuth_deg"] = list(azimuth)
    return ds


def _series_provenance(ds, parts):
    sessions = {p.attrs.get("data_session") for p in parts}
    if len(sessions) > 1:
        raise ValueError("cannot concatenate different data sessions")
    ds = ds.assign_coords(
        uid=(
            "event",
            np.concatenate(
                [np.repeat(p.attrs["uid"], p.sizes["event"]) for p in parts]
            ),
        )
    )
    ds.attrs.update(
        schema="smi_tiled.analysis.v1",
        technique=parts[0].attrs["technique"],
        source_parameters=json.dumps(
            [p.attrs for p in parts], default=lambda v: np.asarray(v).tolist()
        ),
    )
    return ds


def _per_frame(value, index, length, label):
    a = np.asarray(value, dtype=float)
    if a.size == 1:
        return float(a.item())
    if a.shape != (length,):
        raise ValueError(f"{label} does not match the acquired frame count")
    return float(a[index])


def _flat_calibration(raw):
    """Represent an untilted Pilatus plane with one panel (rotation=0 flips columns)."""
    a = raw.attrs
    nx = raw.shape[-1]
    if not np.isclose(a["pixel1"], a["pixel2"], rtol=1e-8, atol=0) or any(
        a.get(k, 0) != 0 for k in ("rot1", "rot2", "rot3")
    ):
        raise ValueError("GISAXS adapter needs an untilted square-pixel detector")
    return WAXSCalibration(
        sample_distance_mm=a["dist"] * 1000,
        pixel_size_mm=a["pixel1"] * 1000,
        beam_center_row=a["poni1"] / a["pixel1"],
        beam_center_col=nx - 1 - a["poni2"] / a["pixel2"],
        panel_col_ranges=((0, nx),),
        panel_offsets_deg=(0.0,),
        panel_row_shifts=(0.0,),
        panel_col_shifts=(0.0,),
        panel_delta_deg=(0.0,),
        rotation_k=0,
        q_horizontal_sign=1.0,
        q_vertical_sign=1.0,
    )


def integrate_gisaxs(
    images,
    *,
    distance_mm,
    center_row,
    center_col,
    energy_ev,
    incidence_deg,
    pixel_mm=0.172,
    valid_mask=None,
    **options,
):
    """Flat-detector GI reduction. Center and mask refer to unrotated input pixels."""
    if not isinstance(images, xr.DataArray):
        a = np.asarray(images)
        images = xr.DataArray(
            a, dims=("row", "col") if a.ndim == 2 else ("frame", "row", "col")
        )
    if images.ndim not in (2, 3):
        raise ValueError("expected one GISAXS image or a stack")
    length = images.shape[0] if images.ndim == 3 else 1
    exposures = []
    for i in range(length):
        img = (
            images if images.ndim == 2 else images.isel({images.dims[0]: i}, drop=True)
        )
        img = img.assign_attrs(
            dist=_per_frame(distance_mm, i, length, "distance") / 1000,
            pixel1=pixel_mm / 1000,
            pixel2=pixel_mm / 1000,
            poni1=_per_frame(center_row, i, length, "center row") * pixel_mm / 1000,
            poni2=_per_frame(center_col, i, length, "center col") * pixel_mm / 1000,
        )
        cal = replace(
            _flat_calibration(img),
            energy_kev=_per_frame(energy_ev, i, length, "energy") / 1000,
        )
        mask = (
            valid_mask
            if valid_mask is None or np.ndim(valid_mask) == 2
            else valid_mask[i]
        )
        exposures.append(
            GIExposure(
                img,
                cal,
                0.0,
                _per_frame(incidence_deg, i, length, "incidence"),
                None if mask is None else np.fliplr(mask),
                frame=i,
                detector="saxs",
            )
        )
    return integrate_gi_group(exposures, **options)


@_with_catalog
def reduce_gi_group(
    runs,
    *,
    catalog=None,
    detector="waxs",
    frames=None,
    incident_angle_deg=None,
    theta_offset=0.0,
    calibration=None,
    arc_deg=None,
    energy_ev=None,
    mask=None,
    waxs_bsx_ref=None,
    combine_conditions=False,
    **integration,
):
    """Reduce one explicit set of compatible GI exposures, or one run.

    `runs` may also contain (selected_run, frame_index) pairs. Multiple runs
    are an explicit scientific grouping. Do not mix different energies or
    incident angles in the stitched map unless `combine_conditions=True`.
    Supply arbitrary per-frame geometry/masks through GIExposure instead.
    `mask` is a rotated valid-pixel array, a callable (raw shape, arm, bsx),
    or a loader polygon spec (raw detector convention).
    """
    if detector not in ("waxs", "saxs"):
        raise ValueError("detector must be waxs or saxs")
    if not isinstance(runs, (list, tuple)):
        runs = [runs]
    loader = L.TiledSMISWAXSLoader()
    exposures = []
    sources = []
    sessions = set()
    identities = set()
    for selected in runs:
        run, index = selected if isinstance(selected, tuple) else (selected, None)
        run = _run(run, catalog)
        start = run.metadata["start"]
        uid = start["uid"]
        sessions.add(start.get("data_session"))
        raw = loader.loadSingleImage(
            uid, detector=detector, _run=run, indexed=True, theta_offset=theta_offset
        )
        if raw is None:
            raise ValueError(f"{uid} has no {detector} images")
        length = raw.shape[0] if raw.ndim == 3 else 1
        idxs = (
            range(length)[_selection(frames)]
            if index is None
            else [range(length)[index]]
        )
        if not len(idxs):
            raise ValueError("no GI frames selected")
        inc = incident_angle_deg
        if inc is None:
            inc = raw.coords.get(
                "incident_angle_deg", raw.attrs.get("smi_incident_angle_deg")
            )
        if inc is None:
            raise ValueError("supply incident_angle_deg: not resolved from run")
        cal_energy = (
            calibration.energy_kev
            if isinstance(calibration, WAXSCalibration)
            else (calibration or {}).get("energy_kev")
        )
        if energy_ev is None and cal_energy is not None:
            energy, energy_source = 1000 * cal_energy, "caller calibration"
        else:
            energy, energy_source = _energy(run, energy_ev)
        geo = loader._loaded_geometry[(uid, detector)]
        if detector == "saxs":
            cal = _flat_calibration(raw)
            arc = 0.0
            bsx = 0.0
            if mask is None or isinstance(mask, (str, Path, dict)):
                spec = (
                    mask
                    if isinstance(mask, dict)
                    else resolve_mask_path(mask, detector)
                )
                valid = make_saxs_mask_from_spec(
                    raw.shape[-2:],
                    spec,
                    active_beamstop=geo.active_beamstop,
                    beamstop_pos_mm=geo.beamstop_pos_mm,
                    beam_center_px=(geo.beam_center_row_px, geo.beam_center_col_px),
                )
                masker = np.fliplr(valid)
            else:
                masker = mask
        else:
            cal = WAXSCalibration(
                beam_center_row=geo.beam_center_row_px,
                beam_center_col=geo.beam_center_col_px,
                pixel_size_mm=geo.pixel_m * 1000,
                theta_zero_deg=geo.theta_zero_deg,
                sample_offset_x_mm=geo.sample_offset_x_mm,
                sample_offset_z_mm=geo.sample_offset_z_mm,
                panel_col_ranges=tuple((p.col_start, p.col_end) for p in geo.panels),
                panel_offsets_deg=tuple(p.offset_deg for p in geo.panels),
                rotation_k=geo.rotation_k,
            )
            arc = (
                arc_deg
                if arc_deg is not None
                else L._read_scan_axis(run, L.WAXS_ARC_FIELD)
            )
            if arc is None:
                raise ValueError("cannot determine WAXS arm angle; supply arc_deg")
            bsx = raw.attrs["smi_waxs_bsx_per_frame"]
            if mask is None or isinstance(mask, (str, Path, dict)):
                ref = (
                    waxs_bsx_ref
                    if waxs_bsx_ref is not None
                    else _per_frame(bsx, 0, length, "bsx")
                    + 4.39 * _per_frame(arc, 0, length, "arc")
                )
                masker = make_waxs_mask_callable(
                    mask
                    if isinstance(mask, dict)
                    else resolve_mask_path(mask, detector),
                    waxs_bsx_ref=ref,
                )
            else:
                masker = mask
        if calibration is not None:
            cal = (
                replace(cal, **calibration)
                if isinstance(calibration, dict)
                else calibration
            )
        if length > 1 and index is None and not combine_conditions:
            integration.setdefault("per_frame", True)
        for i in idxs:
            if (uid, i) in identities:
                raise ValueError("duplicate exposure in GI group")
            identities.add((uid, i))
            theta = _per_frame(arc, i, length, "arc")
            alpha = _per_frame(inc, i, length, "incident angle")
            e = _per_frame(energy, i, length, "energy")
            img = raw if raw.ndim == 2 else raw.isel({raw.dims[0]: i}, drop=True)
            frame_cal = cal
            frame_mask = masker
            if detector == "saxs" and calibration is None and raw.ndim == 3:
                # Apply the same slopes as resolve_saxs_geometry relative to
                # its first-frame datum, in the unrotated detector coordinates.
                def delta(field):
                    if field not in raw.coords:
                        return 0.0
                    pos = raw.coords[field].values
                    return float(pos[i] - pos[0])

                mx, my, mz, pz = (
                    delta(k)
                    for k in (
                        "pil2M_motor_x",
                        "pil2M_motor_y",
                        "pil2M_motor_z",
                        "piezo_z",
                    )
                )
                dr = (
                    my * L._SAXS_BEAM_ROW_PX_PER_MOTOR_Y_MM
                    + mz * L._SAXS_BEAM_ROW_PX_PER_MOTOR_Z_MM
                )
                dc = (
                    mx * L._SAXS_BEAM_COL_PX_PER_MOTOR_X_MM
                    + mz * L._SAXS_BEAM_COL_PX_PER_MOTOR_Z_MM
                )
                frame_cal = replace(
                    cal,
                    beam_center_row=cal.beam_center_row + dr,
                    beam_center_col=cal.beam_center_col - dc,
                    sample_distance_mm=cal.sample_distance_mm
                    + mz
                    + pz * L._SAXS_SDD_DELTA_MM_PER_PIEZO_Z_UM,
                )
                if (dr or dc) and (mask is None or isinstance(mask, (str, Path, dict))):
                    frame_mask = np.fliplr(
                        make_saxs_mask_from_spec(
                            raw.shape[-2:],
                            spec,
                            active_beamstop=geo.active_beamstop,
                            beamstop_pos_mm=geo.beamstop_pos_mm,
                            beam_center_px=(
                                geo.beam_center_row_px + dr,
                                geo.beam_center_col_px + dc,
                            ),
                        )
                    )
            valid = (
                frame_mask(raw.shape[-2:], theta, _per_frame(bsx, i, length, "bsx"))
                if callable(frame_mask)
                else frame_mask
            )
            exposures.append(
                GIExposure(
                    img,
                    replace(frame_cal, energy_kev=e / 1000),
                    theta,
                    alpha,
                    valid,
                    uid,
                    i,
                    detector,
                )
            )
            sources.append(
                {
                    "sample": start.get("sample_name", ""),
                    "sample_id": start.get("sample_id"),
                    "sample_phi": start.get("phi", start.get("sample_phi")),
                    "stream": "primary",
                    "scan_id": start.get("scan_id"),
                    "energy_source": energy_source,
                    "incidence_source": "override"
                    if incident_angle_deg is not None
                    else raw.attrs.get("smi_incident_angle_source"),
                    "geometry_source": "caller calibration"
                    if calibration is not None
                    else "loader + bundled calibration (fallbacks possible)",
                }
            )
    if len(sessions) > 1:
        raise ValueError("GI exposures belong to different data sessions")
    if exposures and not combine_conditions and not integration.get("per_frame", False):
        for field in ("sample_id", "sample_phi"):
            if len({str(s[field]) for s in sources if s[field] is not None}) > 1:
                raise ValueError(
                    f"GI group crosses recorded {field}; select one condition or request per_frame=True"
                )
        labels = [
            re.search(r"(?:^|_)phi([+-]?\d+(?:\.\d+)?)deg(?:_|$)", s["sample"], re.I)
            for s in sources
        ]
        if len({float(m[1]) for m in labels if m}) > 1:
            raise ValueError(
                "GI group crosses encoded sample phi; select one condition or request per_frame=True"
            )
        for values in (
            [e.incidence_deg for e in exposures],
            [e.calibration.energy_kev for e in exposures],
        ):
            if not np.allclose(values, values[0], rtol=1e-5, atol=1e-5):
                integration["per_frame"] = True
                break
    ds = integrate_gi_group(exposures, **integration)
    ds.attrs["exposure_sources"] = json.dumps(sources)
    return ds


@_with_catalog
def reduce_all(run, *, technique=None, catalog=None, **overrides):
    """One automatic entry point. Explicit technique overrides recorded analysis intent.

    `catalog` is the caller's authenticated catalog node (not its URL).
    If acquisition recorded only generic `count`/`scan`, the technique is
    scientifically ambiguous; supply it rather than guessing from motor names.
    """
    if isinstance(run, (tuple, list)):
        if not run:
            raise ValueError("provide at least one selected run")
        ids = [item[0] if isinstance(item, tuple) else item for item in run]
        by_id = (
            _scans(catalog, [i for i in ids if isinstance(i, (int, np.integer))])
            if any(isinstance(i, (int, np.integer)) for i in ids)
            else {}
        )
        if by_id:
            resolved = []
            for ident, item in zip(ids, run):
                if isinstance(ident, (int, np.integer)):
                    item = (
                        (by_id[ident], item[1])
                        if isinstance(item, tuple)
                        else by_id[ident]
                    )
                resolved.append(item)
            run = resolved
        # Normalize aliases and select only recorded scientific parameters.
        # A conflicting group recipe needs an explicit common override.
        prepared = []
        recipes = []
        modes = set()
        sessions = set()
        for item in run:
            node = _run(item[0] if isinstance(item, tuple) else item, catalog)
            start = node.metadata["start"]
            mode, recipe = _resolved_recipe(start, technique)
            prepared.append((node, item[1]) if isinstance(item, tuple) else node)
            sessions.add(start.get("data_session"))
            modes.add(mode)
            recipes.append(recipe)
        if len(modes) != 1 or len(sessions) != 1:
            raise ValueError("incompatible techniques or data sessions in scan group")
        technique = modes.pop()
        run = prepared
        for key in set().union(*recipes) - overrides.keys():
            if (
                any(key not in row for row in recipes)
                or len({json.dumps(row[key], sort_keys=True) for row in recipes}) != 1
            ):
                raise ValueError(
                    f"group has different recorded {key}; supply an explicit override"
                )
            overrides[key] = recipes[0][key]
        if technique in ("nexafs", "xrr", "cdsaxs") and any(
            isinstance(item, tuple) for item in run
        ):
            raise ValueError("use frames=slice(...) for scalar/strip scan groups")
        if technique in ("nexafs", "xrr"):
            return (reduce_xrr if technique == "xrr" else reduce_nexafs)(
                run, catalog=catalog, **overrides
            )
        if technique == "cdsaxs":
            align_order = overrides.pop("alignment_order", None)
            parts = [reduce_cdsaxs(item, catalog=catalog, **overrides) for item in run]
            if align_order is not None:
                if overrides.get("phi_offset_deg", 0.0) != 0:
                    raise ValueError("choose fitted or manual phi offset")
                angles = np.concatenate([p.measured_phi_deg.values for p in parts])
                positions = np.concatenate(
                    [p.center.sel(order=align_order).values for p in parts]
                )
                offset, slope = fit_rotation_zero(angles, positions)
                fitted = []
                for p in parts:
                    settings = {
                        k: p.attrs[k]
                        for k in ("pitch_nm", "center_col", "distance_mm", "pixel_mm")
                    }
                    new = diffraction_orders(
                        p.raw_strip.values,
                        p.measured_phi_deg.values,
                        energy_ev=p.energy_ev.values,
                        orders=p.order.values,
                        phi_offset_deg=offset,
                        half_window=overrides.get("half_window", 7),
                        substrate_optical_depth=p.attrs.get("substrate_optical_depth"),
                        **settings,
                    )
                    new.attrs.update(
                        dict(
                            p.attrs,
                            phi_offset_deg=offset,
                            alignment_order=align_order,
                            alignment_slope=slope,
                        )
                    )
                    fitted.append(new)
                parts = fitted
            return _series_provenance(
                xr.concat(parts, dim="event", join="exact"), parts
            )
        if technique in ("transmission", "swaxs"):
            return reduce_transmission(run, catalog=catalog, **overrides)
        if technique not in ("giwaxs", "gisaxs"):
            raise ValueError(
                "select a GI, spectroscopy or CD-SAXS technique for an explicit scan group"
            )
        return reduce_gi_group(
            run,
            catalog=catalog,
            detector="saxs" if technique == "gisaxs" else "waxs",
            **overrides,
        )
    run = _run(run, catalog)
    start = run.metadata["start"]
    mode, params = _resolved_recipe(start, technique)
    params.update(overrides)
    if mode == "transmission":
        return reduce_transmission(run, catalog=catalog, **params)
    if mode in ("gisaxs", "giwaxs"):
        return reduce_gi_group(
            run,
            catalog=catalog,
            detector="saxs" if mode == "gisaxs" else "waxs",
            **params,
        )
    return {"xrr": reduce_xrr, "nexafs": reduce_nexafs, "cdsaxs": reduce_cdsaxs}[mode](
        run, catalog=catalog, **params
    )


def _resolved_recipe(start, technique):
    names = {
        "transmission": "transmission",
        "swaxs": "transmission",
        "saxs": "transmission",
        "waxs": "transmission",
        "reflection": "reflection",
        "giwaxs": "giwaxs",
        "gisaxs": "gisaxs",
        "xrr": "xrr",
        "nexafs": "nexafs",
        "cdsaxs": "cdsaxs",
    }
    if technique is None:
        candidates = [
            str((start.get("analysis_parameters") or {}).get("technique", ""))
            .lower()
            .replace("-", "")
        ] + [
            str(start.get(key, "")).lower().replace("-", "")
            for key in ("technique", "measurement_type", "geometry", "plan_name")
        ]
        technique = next((names[v] for v in candidates if v in names), None)
    mode = names.get(str(technique).lower().replace("-", ""))
    if mode == "reflection":
        detectors = " ".join(map(str, start.get("detectors", []))).lower()
        choices = [
            name
            for tag, name in [("pil2m", "gisaxs"), ("pil900", "giwaxs")]
            if tag in detectors
        ]
        if len(choices) != 1:
            raise ValueError(
                "reflection run: select gisaxs or giwaxs for the detector of interest"
            )
        mode = choices[0]
    if mode is None:
        raise ValueError(
            "unknown or unrecorded technique: select transmission, giwaxs, gisaxs, xrr, nexafs or cdsaxs"
        )
    # Metadata may record scientific choices, but not filesystem destinations,
    # arbitrary mask paths or client connection parameters.
    gi_keys = {
        "incident_angle_deg",
        "n_qxy",
        "n_qz",
        "pixel_splitting",
        "q_edges",
        "azimuth",
        "theta_offset",
        "per_frame",
        "normalize",
        "min_overlap",
    }
    metadata_keys = {
        "gisaxs": gi_keys,
        "giwaxs": gi_keys,
        "transmission": {
            "n_q",
            "n_chi",
            "pixel_splitting",
            "q_edges",
            "azimuth",
            "target",
            "per_frame",
            "weighting",
        },
        "cdsaxs": {
            "pitch_nm",
            "phi_field",
            "half_width",
            "half_window",
            "orders",
            "phi_offset_deg",
            "substrate_optical_depth",
        },
        "nexafs": {
            "yield_field",
            "roi",
            "image_field",
            "monitor",
            "energy_field",
            "display_scale",
        },
        "xrr": {
            "roi",
            "roi_field",
            "angle_field",
            "attenuation_field",
            "direct_beam",
            "window_points",
            "reference_level",
            "fit_crossovers",
        },
    }[mode]
    params = {
        k: v
        for k, v in (start.get("analysis_parameters") or {}).items()
        if k in metadata_keys
    }
    if "yield_field" in params:
        params["field"] = params.pop("yield_field")
    return mode, params


@_with_catalog
def reduce_transmission(
    run,
    *,
    catalog=None,
    q_edges=None,
    azimuth=(-180.0, 180.0),
    target="merged",
    per_frame=False,
    weighting="counts",
    peaks=None,
    fit_options=None,
    backgrounds=None,
    **parameters,
):
    """Automatic SWAXS pipeline; optional sector/energy-series products from a chosen map."""
    if backgrounds:
        for detector, spec in backgrounds.items():
            if detector not in ("saxs", "waxs"):
                raise ValueError("background detector must be saxs or waxs")
            ref = _run(spec["run"], catalog)
            idx = spec.get("frame", 0)
            field = L.SAXS_IMAGE_FIELD if detector == "saxs" else L.WAXS_IMAGE_FIELD
            node = L._get_primary_field_node(ref, field)
            if not isinstance(idx, int) or idx < 0 or idx >= node.shape[0]:
                raise ValueError("invalid background frame")
            bg = np.asarray(node.read(slice=np.s_[idx : idx + 1]), float)
            if bg.ndim == 4:
                bg = np.nanmean(bg, axis=1)
            if bg.ndim != 3:
                raise ValueError("unsupported background image dimensions")
            region = None
            if spec.get("region") is not None:
                ys, xs = _roi_slices(bg.shape[-2:], spec["region"])
                region = np.zeros(bg.shape[-2:], bool)
                region[ys, xs] = True
            if region is None and spec.get("scale") is None:
                raise ValueError("select a background scale or normalization region")
            kw = dict(parameters.get(detector + "_kwargs") or {})
            kw.update(
                background=bg[0],
                background_region=region,
                background_scale=spec.get("scale"),
                background_source={
                    "uid": ref.metadata["start"]["uid"],
                    "frame": idx,
                    "region": spec.get("region"),
                },
            )
            parameters[detector + "_kwargs"] = kw
    if isinstance(run, (list, tuple)):
        from .integrator import merge_multiple_qchi

        if per_frame or peaks is not None:
            raise ValueError(
                "use separate run calls for frame-resolved fits, or fit_energy_profiles on selected profiles"
            )
        maps = []
        sources = []
        sessions = set()
        for selected in run:
            item, index = selected if isinstance(selected, tuple) else (selected, None)
            one = _run(item, catalog)
            start = one.metadata["start"]
            params = dict(parameters)
            if index is not None:
                if index < 0:
                    raise ValueError("supply a nonnegative source frame")
                params["frames"] = slice(index, index + 1)
            # Only aggregate products are consumed for this explicit group.
            params.setdefault("build_frame_qchi", False)
            params.setdefault("build_detector_ds", False)
            rr = reduce_smi_combined(start["uid"], run=one, **params)
            if target not in ("merged", "saxs", "waxs"):
                raise ValueError("invalid transmission map target")
            det = None if target == "merged" else getattr(rr, target)
            if target != "merged" and det is None:
                raise ValueError(f"{target} missing from selected run")
            maps.append(rr.merged_qchi if target == "merged" else det["q_chi"])
            sources.append(rr.reduction_parameters)
            sessions.add(start.get("data_session"))
        if len(sessions) > 1:
            raise ValueError("cannot merge different data sessions")
        if not maps:
            raise ValueError("empty transmission group")
        ds = merge_multiple_qchi(
            maps, n_q=parameters.get("n_q", 2000), n_chi=parameters.get("n_chi", 360)
        )
        if q_edges is not None:
            ds = radial_sector(ds, q_edges, azimuth=azimuth, weighting=weighting)
        ds.attrs.update(
            source_parameters=json.dumps(sources),
            technique="transmission",
            detector_target=target,
        )
        return ds
    run = _run(run, catalog)
    result = reduce_smi_combined(run.metadata["start"]["uid"], run=run, **parameters)
    if q_edges is None:
        if (
            peaks is not None
            or per_frame
            or target != "merged"
            or tuple(azimuth) != (-180.0, 180.0)
        ):
            raise ValueError("supply q_edges for a sector reduction")
        return result
    if target == "merged":
        if per_frame:
            raise ValueError("select a detector for per-frame q/chi maps")
        data = result.merged_qchi
    elif target in ("saxs", "waxs"):
        output = getattr(result, target)
        data = (
            None if output is None else output["q_chi_frames" if per_frame else "q_chi"]
        )
    else:
        raise ValueError("target must be saxs, waxs, or merged")
    if data is None:
        raise ValueError("requested q/chi product unavailable")
    if per_frame:
        ds = xr.concat(
            [
                radial_sector(
                    data.isel(frame=i), q_edges, azimuth=azimuth, weighting=weighting
                )
                for i in range(data.sizes["frame"])
            ],
            dim="frame",
        )
    else:
        ds = radial_sector(data, q_edges, azimuth=azimuth, weighting=weighting)
    if peaks is not None:
        from .profiles import fit_energy_profiles

        if not per_frame:
            raise ValueError("energy peak fits require per_frame=True")
        energy, src = _energy(run)
        energies = np.broadcast_to(
            _select(energy, _selection(parameters.get("frames"))), (ds.sizes["frame"],)
        )
        ds = fit_energy_profiles(
            ds.q.values, ds.intensity.values, energies, peaks, **(fit_options or {})
        )
        ds.attrs["energy_source"] = src
    return _provenance(
        ds, run, "transmission", target=target, azimuth=azimuth, weighting=weighting
    )
