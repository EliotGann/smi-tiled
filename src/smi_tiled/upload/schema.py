"""Catalog hierarchy and metadata schema for SMI reduced-data Tiled sandbox.

Layout
------
    smi/processed/
      <proposal_id>/         ← optional top-level grouping
        <uid>/<revision>/    ← selected by the UID node's active_revision
          merged_iq          ← xr.Dataset on (q,)
          merged_qchi        ← xr.Dataset on (q, chi)
          per_frame_iq       ← xr.Dataset on (frame, q)
          per_frame_qchi/    ← group: xr.Dataset per detector (q, chi, frame)
          line_cuts/         ← group: xr.Dataset per cut (frame?, axis)
          peak_fits          ← xr.Dataset on (peak, frame)

Each ``<uid>`` node carries the full reduction provenance as metadata
(see :data:`PROVENANCE_FIELDS`) plus a ``reduction_hash`` for
stale-cache detection.
"""
from __future__ import annotations

#: Names of the xr.Dataset / group products that may be stored under a
#: ``<uid>`` node.  All entries beyond ``merged_iq`` are optional and
#: only written when the corresponding reduction product is non-None.
REDUCED_DATA_KEYS: tuple[str, ...] = (
    "merged_iq",
    "merged_qchi",
    "per_frame_iq",
    "per_frame_qchi",   # group keyed by detector ("saxs", "waxs")
    "line_cuts",        # group keyed by LineCutSpec.resolved_name()
    "peak_fits",
)

#: Fields copied from the source run + reduction params into per-node metadata.
#: Used both for inspection and for ``reduction_hash`` computation.
PROVENANCE_FIELDS: tuple[str, ...] = (
    # source run identity
    "uid", "scan_id", "sample_name", "plan_name",
    # source geometry
    "energy_kev", "sdd_mm",
    "detector_kinds",          # ('saxs',) / ('waxs',) / ('saxs', 'waxs')
    "geometry", "incident_angle_deg",
    # reduction parameters
    "n_q", "n_chi",
    "pixel_splitting", "dezinger_threshold", "dezinger_kernel",
    "saxs_q_cutoff", "saxs_agbh_ring_order", "saxs_q_margin_fraction",
    "waxs_beam_col_per_arc_deg", "solid_angle_correction",
    "saxs_beam_delta_px", "waxs_beam_delta_px", "saxs_distance_delta_mm",
    "saxs_mask_hash", "waxs_mask_hash",
    # derived-stage spec hashes (set by UploadSession from the result)
    "virtual_axes_spec_hash",
    "line_cuts_spec_hash",
    "peak_fits_spec_hash",
    # package identity
    "smi_tiled_version",
    "reduction_hash",
    "upload_timestamp",
)


def catalog_path_for(uid: str, proposal_id: str | None = None) -> tuple[str, ...]:
    """Return the slash-segment catalog path for a given UID.

    Two-level layout if a proposal_id is supplied; otherwise flat.
    """
    parts = (str(proposal_id), str(uid)) if proposal_id is not None else (str(uid),)
    if any(not part or part in (".", "..") or "/" in part for part in parts):
        raise ValueError("UID and proposal ID must each be a single catalog key")
    return parts


def result_datasets(result):
    """Named datasets for export/publishing; no connection, data read or write.

    Keep the established transmission product names. Native technique datasets
    carry their own coordinates and provenance and remain one labeled dataset.
    """
    import xarray as xr
    from ..integrator import CombinedReductionResult, GIReductionResult

    if isinstance(result, xr.Dataset):
        return {'analysis': result}
    if isinstance(result, GIReductionResult):
        products = {'gi_map': result.summed_ds, 'gi_frames': result.q_chi_frames}
    elif isinstance(result, CombinedReductionResult):
        products = {k: getattr(result, k) for k in ('merged_iq', 'merged_qchi', 'per_frame_iq')}
        products.update({f'per_frame_qchi/{key}': ds for key, ds in (result.per_frame_qchi or {}).items()})
    else:
        raise TypeError('expected a labeled analysis result')
    products.update({f'line_cuts/{key}': ds for key, ds in (result.line_cuts or {}).items()})
    products['peak_fits'] = result.peak_fits
    return {name: ds for name, ds in products.items() if ds is not None}
