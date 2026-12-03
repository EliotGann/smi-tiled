"""Offline regression tests for bounded primary and image reads."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from smi_tiled import loader


class ArrayNode:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.shape = self.value.shape
        self.read_count = 0

    def read(self):
        self.read_count += 1
        return self.value


class DataFrameClient:
    def __init__(self, table):
        self.table = table
        self.read_count = 0

    def read(self):
        self.read_count += 1
        return self.table


class Primary:
    def __init__(self, fields, table=None):
        self.fields = fields
        self.base = {"internal": DataFrameClient(table)} if table is not None else None

    def __iter__(self):
        return iter(self.fields)

    def __getitem__(self, key):
        return self.fields[key]


class Run:
    def __init__(self, primary):
        self.primary = primary
        self.metadata = {"start": {"uid": "performance-test", "scan_id": 1}}

    def __getitem__(self, key):
        if key == "primary":
            return self.primary
        raise KeyError(key)


@pytest.fixture(autouse=True)
def clear_loader_cache():
    loader.clear_baseline_cache()
    yield
    loader.clear_baseline_cache()


def test_inference_reuses_bulk_scalars_and_preserves_frame_order():
    table = pd.DataFrame({"seq_num": [2, 1, 3], "waxs_arc": [20., 10., 30.]})
    fields = {name: ArrayNode(table[name]) for name in table.columns}
    fields["pil900KW_image"] = ArrayNode(np.zeros((3, 2, 2)))
    run = Run(Primary(fields, table))

    loader.infer_detectors_and_steps(run)
    np.testing.assert_array_equal(loader._read_scan_axis(run, "waxs_arc"), [10., 20., 30.])
    assert loader._primary_scalar(run, "waxs_arc") == 10.
    np.testing.assert_array_equal(loader._get_primary_scalar_fields(run)["seq_num"], [2, 1, 3])
    assert run.primary.base["internal"].read_count == 1
    assert all(node.read_count == 0 for node in fields.values())


def test_nested_data_layout_keeps_primary_and_internal_fallbacks():
    class NestedPrimary(Primary):
        def __getitem__(self, key):
            if key == "data":
                return {"motor": self.fields["motor"]}
            return super().__getitem__(key)

    fields = {"motor": ArrayNode([1., 2.]), "extra": ArrayNode([7., 8.])}
    primary = NestedPrimary(fields, pd.DataFrame({"motor": [90., 91.]}))
    run = Run(primary)
    loader.infer_detectors_and_steps(run)
    assert loader._has_primary_field(run, "extra")
    np.testing.assert_array_equal(loader._read_scan_axis(run, "motor"), [1., 2.])


def test_composite_table_avoids_probing_missing_filename(monkeypatch):
    import tiled.client.composite

    monkeypatch.setattr(tiled.client.composite, "CompositeClient", Primary)
    table = pd.DataFrame({"seq_num": [1], "motor": [2.]})
    primary = Primary({name: ArrayNode(table[name]) for name in table.columns}, table)
    run = Run(primary)
    loader.infer_detectors_and_steps(run)

    def forbidden(*args, **kwargs):
        raise AssertionError("missing filename should not be probed")

    monkeypatch.setattr(loader, "_read_primary_internal_array", forbidden)
    monkeypatch.setattr(loader, "_get_primary_field_node", forbidden)
    assert loader._read_target_file_name_raw(run) is None
    assert not loader._has_primary_internal_field(run, "missing")


def test_composite_listing_is_reused_without_a_bulk_table(monkeypatch):
    import tiled.client.composite

    class CountingPrimary(Primary):
        def __init__(self, fields):
            super().__init__(fields)
            self.listings = 0

        def __iter__(self):
            self.listings += 1
            return super().__iter__()

    monkeypatch.setattr(tiled.client.composite, "CompositeClient", CountingPrimary)
    primary = CountingPrimary({"motor": ArrayNode([1.])})
    run = Run(primary)
    assert loader._has_primary_field(run, "motor")
    assert not loader._has_primary_field(run, "missing")
    assert primary.listings == 1

    def forbidden(*args, **kwargs):
        raise AssertionError("known missing fields must not be probed")

    monkeypatch.setattr(loader, "_read_primary_internal_array", forbidden)
    monkeypatch.setattr(loader, "_get_primary_field_node", forbidden)
    assert loader._read_target_file_name_raw(run) is None
    assert not loader._has_primary_internal_field(run, "missing")


def test_dask_client_reuses_context_and_node_path(monkeypatch):
    from types import SimpleNamespace
    import tiled.client.constructors

    context = object()
    client = loader.TiledSMISWAXSLoader(catalog="smi/migration")
    monkeypatch.setattr(client, "_get_root_client",
                        lambda: SimpleNamespace(context=context, path_parts=["base", ""]))
    calls = []

    def from_context(ctx, **kwargs):
        calls.append((ctx, kwargs))
        return {"smi": {"migration": {"uid": "dask-run"}}}

    monkeypatch.setattr(tiled.client.constructors, "from_context", from_context)
    assert client._get_dask_run("uid") == "dask-run"
    assert client._get_dask_run("uid") == "dask-run"
    assert calls == [(context, {"structure_clients": "dask", "node_path_parts": ["base"]})]


def test_missing_detector_does_not_open_dask_client(monkeypatch):
    client = loader.TiledSMISWAXSLoader()
    run = Run(Primary({"motor": ArrayNode([1.])}))

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected run lookup or dask connection")

    monkeypatch.setattr(client, "_get_run", forbidden)
    monkeypatch.setattr(client, "_get_dask_run", forbidden)
    assert client.loadSingleImage("uid", detector="saxs", _run=run) is None


@pytest.mark.parametrize("detector,field", [
    ("saxs", loader.SAXS_IMAGE_FIELD),
    ("waxs", loader.WAXS_IMAGE_FIELD),
])
def test_complete_image_cache_does_not_open_dask_client(tmp_path, monkeypatch, detector, field):
    import h5py

    pytest.importorskip("dask.array")
    images = np.arange(6, dtype="i4").reshape(1, 2, 3)
    path = tmp_path / "cached.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(f"images/{field}", data=images)
    run = Run(Primary({field: ArrayNode(images)}))
    client = loader.TiledSMISWAXSLoader()

    def forbidden(*args, **kwargs):
        raise AssertionError("complete cached image must not be fetched")

    monkeypatch.setattr(client, "_get_dask_run", forbidden)
    monkeypatch.setattr(loader, "_read_primary_field", forbidden)
    result = client.loadSingleImage("uid", detector=detector, _run=run,
                                    image_cache_path=path)
    np.testing.assert_array_equal(np.asarray(result).reshape(images.shape), images)


def test_incomplete_image_cache_still_opens_tiled_client(tmp_path, monkeypatch):
    import h5py

    field = loader.WAXS_IMAGE_FIELD
    images = np.arange(6, dtype="i4").reshape(1, 2, 3)
    path = tmp_path / "partial.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(f"images/{field}", data=np.zeros_like(images))
        f.create_dataset(f"images_filled/{field}", data=[0])
    run = Run(Primary({field: ArrayNode(images)}))
    client = loader.TiledSMISWAXSLoader()
    calls = []
    monkeypatch.setattr(client, "_get_dask_run", lambda uid: calls.append(uid))
    monkeypatch.setattr(loader, "_read_primary_field", lambda run, field: images)
    result = client.loadSingleImage("uid", detector="waxs", _run=run,
                                    image_cache_path=path)
    assert calls == ["uid"]
    np.testing.assert_array_equal(np.asarray(result), images)


def test_scalar_fallback_does_not_read_camera_or_detector_images():
    fields = {
        "motor": ArrayNode([1., 2.]),
        "OAV_writing_image": ArrayNode(np.zeros((2, 3, 4, 3))),
        "pil2M_image": ArrayNode(np.zeros((2, 3, 4))),
    }
    run = Run(Primary(fields))
    assert list(loader._get_primary_scalar_fields(run)) == ["motor"]
    assert fields["motor"].read_count == 1
    assert fields["OAV_writing_image"].read_count == 0
    assert fields["pil2M_image"].read_count == 0


def test_image_cache_streams_once_and_reopens_without_a_locked_handle(tmp_path):
    import h5py
    da = pytest.importorskip("dask.array")
    from dask import delayed

    calls = []

    @delayed
    def frame(i):
        calls.append(i)
        return np.full((1, 2, 3), i, dtype="i4")

    source = da.concatenate([da.from_delayed(frame(i), (1, 2, 3), "i4")
                             for i in range(3)])
    raw = xr.DataArray(source, dims=("frame", "y", "x"), attrs={"test": 1})
    path = tmp_path / "scan.h5"
    with h5py.File(path, "w") as f:
        loader._write_image_source(f.require_group("images"), "detector", source)

    assert sorted(calls) == [0, 1, 2]
    cached = loader._reuse_cached_raw(raw, path, "detector")
    assert cached.attrs == raw.attrs
    with h5py.File(path, "a") as f:
        f.create_group("reduction")
    np.testing.assert_array_equal(cached.values[:, 0, 0], [0, 1, 2])
    assert sorted(calls) == [0, 1, 2]  # no second source fetch


def test_failed_image_write_never_publishes_partial_stack(tmp_path):
    import h5py

    class BrokenSource:
        ndim = 3
        shape = (5, 2, 2)
        dtype = np.dtype("i4")

        def __getitem__(self, selection):
            if selection.start:
                raise OSError("read failed")
            return np.zeros((4, 2, 2), dtype=self.dtype)

    with h5py.File(tmp_path / "partial.h5", "w") as f:
        group = f.create_group("images")
        with pytest.raises(OSError, match="read failed"):
            loader._write_image_source(group, "detector", BrokenSource())
        assert list(group) == []


def test_populate_cache_uses_provided_images_without_refetch(tmp_path, monkeypatch):
    import h5py

    run = Run(Primary({"motor": ArrayNode([1., 2.])}))
    monkeypatch.setattr(loader, "_read_baseline", lambda run: None)
    monkeypatch.setattr(loader, "_read_target_file_name_raw", lambda run: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("must not refetch images from tiled")

    monkeypatch.setattr(loader, "_read_primary_field", forbidden)
    images = np.arange(12, dtype="i4").reshape(2, 2, 3)
    path = tmp_path / "scan.h5"
    loader.populate_cache("uid", run, cache_path=path,
                          image_data={loader.SAXS_IMAGE_FIELD: images})
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["images/pil2M_image"][:], images)
        assert "pil900KW_image" not in f["images"]
