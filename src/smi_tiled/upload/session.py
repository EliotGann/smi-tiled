"""``UploadSession`` — write reduced SMI data to a writable Tiled catalog.

This is the central object users interact with.  It encapsulates:

  - the writable Tiled client (authenticated as needed),
  - the catalog hierarchy convention (see :mod:`smi_tiled.upload.schema`),
  - upload / retrieval / staleness logic.

"""
from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

import xarray as xr

from .hash import reduction_hash
from .schema import (
    PROVENANCE_FIELDS,
    REDUCED_DATA_KEYS,
    catalog_path_for,
)


OverwritePolicy = Literal["never", "always", "if_stale"]
SMI_TILED_URI = "https://tiled.nsls2.bnl.gov"


def _write_dataset(parent, dataset, key, tags):
    """Use Tiled's xarray layout, setting access tags on every child."""
    import dask
    from tiled.structures.core import Spec

    node = parent.create_container(key=key, specs=[Spec("xarray_dataset")],
                                   metadata={"attrs": dataset.attrs}, access_tags=tags)
    for name, variable in dataset.variables.items():
        spec = "xarray_coord" if name in dataset.coords else "xarray_data_var"
        # Tiled uploads the blocks of a chunked array on dask's thread pool.
        # One block at a time keeps a large upload from flooding the server.
        with dask.config.set(scheduler="threads", num_workers=1):
            node.write_array(variable.data, key=name, dims=variable.dims, specs=[Spec(spec)],
                             metadata={"attrs": variable.attrs}, access_tags=tags)


@dataclass
class UploadResult:
    """Outcome of a single :meth:`UploadSession.upload` call."""

    uid: str
    catalog_url: str
    new_node: bool          # True if the node was created on this call
    reduction_hash: str
    skipped: bool = False   # True if overwrite='never' and node existed
    written_keys: tuple[str, ...] = ()


@dataclass
class UploadSession:
    """Writable Tiled session for SMI reduced data.

    Parameters
    ----------
    tiled_uri : str
        NSLS-II Tiled server URI.
    catalog : str
        Slash-separated catalog path within the server (e.g.
        ``"smi/processed"``).
    proposal_id : str, optional
        If supplied, scans are stored under
        ``<catalog>/<proposal_id>/<uid>``.  Otherwise the flat layout
        ``<catalog>/<uid>`` is used.
    """

    tiled_uri: str = SMI_TILED_URI
    catalog: str = "smi/processed"
    proposal_id: str | None = None
    reader: Any = field(default=None, repr=False)  # optional already-authenticated root

    _client: Any = field(default=None, init=False, repr=False)
    _catalog_node: Any = field(default=None, init=False, repr=False)
    _reader: Any = field(default=None, init=False, repr=False)

    # ----------------------------------------------------------------
    # Tiled client lifecycle
    # ----------------------------------------------------------------

    def _connect(self) -> Any:
        if self._client is not None:
            return self._client
        # Lazy import — only needed when actually talking to a server.
        from tiled.client import from_uri  # type: ignore[import-not-found]
        if self.tiled_uri.rstrip("/") != SMI_TILED_URI:
            raise ValueError("The SMI workstation writing key is only for the NSLS-II Tiled server")
        self._client = from_uri(SMI_TILED_URI, timeout=60,
                                api_key=os.environ["TILED_BLUESKY_WRITING_API_KEY_SMI"])
        return self._client

    def _read_root(self):
        if self.reader is not None:
            if self.reader.context.api_key:
                raise ValueError("The read client must use a personal Tiled login")
            return self.reader
        if self._reader is None:
            from tiled.client import from_uri

            if os.environ.get("TILED_API_KEY"):
                raise ValueError("Unset TILED_API_KEY to use your personal Tiled login for reads")
            self._reader = from_uri(self.tiled_uri, timeout=60)
        return self._reader

    def close(self):
        """Close connections opened here, leaving a supplied reader open."""
        for root in (self._client, self._reader):
            if root is not None:
                root.context.close()
        self._client = self._reader = self._catalog_node = None

    def _get_catalog(self) -> Any:
        parts = self.catalog.split("/")
        if parts[:2] != ["smi", "processed"] or any(p in ("", ".", "..") for p in parts):
            raise ValueError("Uploads must target smi/processed or a group below it")
        if self._catalog_node is not None:
            return self._catalog_node
        node = self._connect()
        for segment in parts:
            node = node[segment]
        self._catalog_node = node
        return node

    # ----------------------------------------------------------------
    # Write paths
    # ----------------------------------------------------------------

    def upload(
        self,
        result: Any,                          # CombinedReductionResult
        *,
        overwrite: OverwritePolicy = "if_stale",
        extra_params: dict[str, Any] | None = None,
    ) -> UploadResult:
        """Publish a :class:`CombinedReductionResult` to the processed catalog.

        Parameters
        ----------
        result : CombinedReductionResult
            From :func:`smi_tiled.integrator.reduce_smi_combined`.
        overwrite : {'never', 'always', 'if_stale'}
            How to handle an existing node for the same UID.
        extra_params : dict, optional
            Additional reduction parameters to feed into the
            ``reduction_hash`` (e.g. mask file paths, env metadata).
        """
        if overwrite not in ("if_stale", "never", "always"):
            raise ValueError(f"Unknown overwrite policy: {overwrite}")
        products = {key: getattr(result, key, None) for key in REDUCED_DATA_KEYS}
        if products["merged_iq"] is None:
            raise ValueError("A reduction must contain merged_iq")
        params = dict(extra_params or {})
        params["resolved"] = getattr(result, "reduction_parameters", None)
        params["products"] = [key for key, value in products.items() if value is not None]
        metadata = self._provenance_dict(result, params)
        metadata["reduction_parameters"] = params["resolved"]
        path = self._node_path(result.uid)
        source = self._read_root()["smi", "migration", result.uid]
        if source.metadata["start"]["uid"] != result.uid:
            raise ValueError("Source run UID does not match the reduction")
        tags = list(source.access_tags)
        if not tags or not all(isinstance(tag, str) and tag for tag in tags):
            raise ValueError("Cannot publish without the migration run's access tags")
        metadata.update(source_uid=result.uid, source_catalog="smi/migration")
        parent = self._get_catalog()
        for segment in path[:-1]:
            try:
                parent = parent[segment]
            except KeyError:
                parent = parent.create_container(key=segment, access_tags=tags)
            if set(parent.access_tags) != set(tags):
                raise ValueError("Destination grouping has different access tags than the source run")
        try:
            scan = parent[path[-1]]
            if scan.metadata.get("uid") != result.uid or set(scan.access_tags) != set(tags):
                raise ValueError(f"Destination {path} has a different UID or access tags")
        except KeyError:
            scan = parent.create_container(key=path[-1], metadata={"uid": result.uid}, access_tags=tags)
        active = scan.metadata.get("active_revision")
        if active and (overwrite == "never" or (
            overwrite == "if_stale" and scan.metadata["reduction_hash"] == metadata["reduction_hash"]
        )):
            return UploadResult(result.uid, scan.uri, False, scan.metadata["reduction_hash"], skipped=True)

        # Publish only after every array is written. A failed transfer leaves
        # the previous revision readable and can be retried without deletion.
        revision = uuid4().hex
        node = scan.create_container(key=revision, access_tags=tags)
        for key in params["products"]:
            product = products[key]
            if isinstance(product, dict):
                group = node.create_container(key=key, access_tags=tags)
                for name, dataset in product.items():
                    _write_dataset(group, dataset, name, tags)
            else:
                _write_dataset(node, product, key, tags)
        metadata["active_revision"] = revision
        scan.replace_metadata(metadata=metadata)
        return UploadResult(result.uid, scan.uri, not active, metadata["reduction_hash"],
                            written_keys=tuple(params["products"]))

    def reduce_and_upload(
        self,
        uid: str,
        *,
        overwrite: OverwritePolicy = "if_stale",
        **reduce_kwargs: Any,
    ) -> UploadResult:
        """Convenience: reduce a UID and upload in one call.

        Equivalent to::

            from smi_tiled import reduce_smi_combined
            result = reduce_smi_combined(uid=uid, **reduce_kwargs)
            session.upload(result, overwrite=overwrite)
        """
        from smi_tiled import reduce_smi_combined
        if reduce_kwargs.get("catalog", "smi/migration") != "smi/migration":
            raise ValueError("Processed uploads require a source run in smi/migration")
        reduce_kwargs["run"] = self._read_root()["smi", "migration", uid]
        result = reduce_smi_combined(uid=uid, **reduce_kwargs)
        return self.upload(result, overwrite=overwrite,
                           extra_params={k: v for k, v in reduce_kwargs.items() if k not in ("run", "progress")})

    # ----------------------------------------------------------------
    # Read paths
    # ----------------------------------------------------------------

    def get_merged_iq(self, uid: str) -> xr.Dataset:
        """Fetch the cached merged I(q) for *uid*."""
        return self._get_product(uid, "merged_iq")

    def get_merged_qchi(self, uid: str) -> xr.Dataset:
        """Fetch the cached merged I(q, chi) for *uid*."""
        return self._get_product(uid, "merged_qchi")

    def get_per_frame_iq(self, uid: str) -> xr.Dataset:
        """Fetch the cached per-frame I(q) for *uid*."""
        return self._get_product(uid, "per_frame_iq")

    def get_per_frame_qchi(self, uid: str) -> dict[str, xr.Dataset]:
        """Fetch the cached per-frame I(q, chi) group for *uid*.

        Returns a ``{detector: Dataset}`` mapping (e.g. ``{"saxs": ds,
        "waxs": ds}``).
        """
        return self._get_product(uid, "per_frame_qchi")

    def get_line_cuts(self, uid: str) -> dict[str, xr.Dataset]:
        """Fetch the cached line-cut group for *uid*."""
        return self._get_product(uid, "line_cuts")

    def get_peak_fits(self, uid: str) -> xr.Dataset:
        """Fetch the cached peak-fit Dataset for *uid*."""
        return self._get_product(uid, "peak_fits")

    def _get_product(self, uid: str, key: str) -> Any:
        if key not in REDUCED_DATA_KEYS:
            raise ValueError(
                f"key must be one of {REDUCED_DATA_KEYS}, got {key!r}"
            )
        scan = self._read_root()[(*self.catalog.split("/"), *self._node_path(uid))]
        node = scan[scan.metadata["active_revision"], key]
        if key in ("per_frame_qchi", "line_cuts"):
            return {name: child.read(optimize_wide_table=False) for name, child in node.items()}
        return node.read(optimize_wide_table=False)

    # ----------------------------------------------------------------
    # Inspection
    # ----------------------------------------------------------------

    def status(self, uid: str) -> dict[str, Any]:
        """Return whether a complete revision exists and its provenance."""
        catalog = self._read_root()[tuple(self.catalog.split("/"))]
        try:
            scan = catalog[self._node_path(uid)]
        except KeyError:
            return {"uid": uid, "exists": False}
        return {**scan.metadata, "exists": bool(scan.metadata.get("active_revision"))}

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------

    def _node_path(self, uid: str) -> tuple[str, ...]:
        return catalog_path_for(uid, proposal_id=self.proposal_id)

    @staticmethod
    def _derived_spec_hashes(result: Any) -> dict[str, str | None]:
        """Compute spec hashes for the derived-stage products on *result*.

        Each hash is ``None`` when the corresponding product was not
        produced.  The hashes are deterministic over the spec content
        (not the fitted/cut arrays) so they participate in the overall
        ``reduction_hash`` and trigger re-upload when the spec changes.
        """
        from .hash import reduction_hash as _rh

        out: dict[str, str | None] = {
            "virtual_axes_spec_hash": None,
            "line_cuts_spec_hash": None,
            "peak_fits_spec_hash": None,
        }
        per_frame_iq = getattr(result, "per_frame_iq", None)
        if per_frame_iq is not None:
            fn_cols = sorted(
                str(n) for n in per_frame_iq.data_vars
                if str(n).startswith("fn:")
            )
            if fn_cols:
                out["virtual_axes_spec_hash"] = _rh({"fn_columns": fn_cols})
        line_cuts = getattr(result, "line_cuts", None)
        if line_cuts:
            specs = [ds.attrs for ds in line_cuts.values()]
            out["line_cuts_spec_hash"] = _rh({"cuts": specs})
        peak_fits = getattr(result, "peak_fits", None)
        if peak_fits is not None:
            out["peak_fits_spec_hash"] = _rh(
                {"peaks": list(peak_fits.attrs.get("peaks", []))}
            )
        return out

    @staticmethod
    def _provenance_dict(
        result: Any,
        reduction_params: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Build the metadata payload attached to the <uid> node."""
        scan_info = getattr(result, "scan_info", None) or {}
        rd: dict[str, Any] = {
            "uid": result.uid,
            "scan_id": scan_info.get("scan_id"),
            "sample_name": scan_info.get("sample_name"),
            "plan_name": scan_info.get("plan_name"),
            "geometry": getattr(result, "geometry", None),
            "incident_angle_deg": getattr(result, "incident_angle_deg", None),
            "upload_timestamp": _dt.datetime.now(
                _dt.timezone.utc
            ).isoformat(timespec="seconds"),
        }
        if reduction_params:
            rd.update({k: v for k, v in reduction_params.items()
                       if k in PROVENANCE_FIELDS and k not in rd})
        # Include the derived-stage spec hashes so reduction_hash
        # invalidates correctly when the user changes cut/peak/virtual
        # axis specs.
        derived_hashes = UploadSession._derived_spec_hashes(result)
        rd.update({k: v for k, v in derived_hashes.items() if v is not None})
        hash_inputs = dict(reduction_params or {})
        hash_inputs.update({k: v for k, v in derived_hashes.items()
                            if v is not None})
        rd["reduction_hash"] = reduction_hash(hash_inputs)
        try:
            from smi_tiled import __version__ as _v
            rd["smi_tiled_version"] = _v
        except Exception:
            pass
        return rd
