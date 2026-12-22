"""Lossless numeric dataset bundles and explicit one-dimensional text exports."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import xarray as xr


@contextmanager
def _new_output(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.link(temp, path)  # Atomic publish; never replace another export.
        finally:
            temp.unlink(missing_ok=True)


def export_dataset(ds, path):
    """Export named coordinates, values and attributes, without pickled objects."""
    if not isinstance(ds, xr.Dataset):
        raise TypeError("select an xarray Dataset product")
    schema = ds.to_dict(data=False)
    arrays = {}
    for i, (name, v) in enumerate(ds.variables.items()):
        data = np.asarray(v.values)
        if data.dtype.hasobject:
            if not all(isinstance(x, str) for x in data.flat):
                raise ValueError(f"unsupported object array: {name}")
            data = data.astype(str)
        key = f"v{i}"
        arrays[key] = data
        schema["coords" if name in ds.coords else "data_vars"][name]["key"] = key
    arrays["schema"] = json.dumps(schema, default=lambda v: np.asarray(v).tolist())
    with _new_output(path) as output:
        np.savez_compressed(output, **arrays)


def load_dataset(path):
    with np.load(path, allow_pickle=False) as bundle:
        schema = json.loads(bundle["schema"].item())
        for kind in ("coords", "data_vars"):
            for var in schema[kind].values():
                var["data"] = bundle[var.pop("key")]
        return xr.Dataset.from_dict(schema)


def export_columns(ds, path, columns):
    """Write same-axis numeric coordinates/columns in declared order with units."""
    variables = [ds[k] for k in columns]
    if not variables or any(
        v.ndim != 1 or v.dims != variables[0].dims or v.dtype.kind not in "biuf"
        for v in variables
    ):
        raise ValueError("select numeric columns on a single shared dimension")
    header = " ".join(f"{v.name}[{v.attrs.get('units', '1')}]" for v in variables)
    with _new_output(path) as output:
        np.savetxt(
            output, np.column_stack([v.values for v in variables]), header=header
        )


def export_gi_npz(ds, path):
    """Legacy Freychet NPZ: qxy/qz in Å⁻¹, image rows descending in qz.

    Unobserved bins are zero in this compatibility export. Use export_dataset
    to preserve separate weights, signed measurements, frame IDs and provenance.
    """
    image = ds.intensity.transpose("qxy", "qz").values
    counts = ds.counts.transpose("qxy", "qz").values
    if np.any(np.diff(ds.qxy) <= 0) or np.any(np.diff(ds.qz) <= 0):
        raise ValueError("expected increasing native axes")
    with _new_output(path) as output:
        np.savez_compressed(
            output,
            image=np.where(counts > 0, image, 0.0).T[::-1],
            qxy=ds.qxy.values / 10,
            qz=ds.qz.values / 10,
        )
