from types import SimpleNamespace

import pytest
import xarray as xr

from smi_tiled.upload import UploadSession
from smi_tiled.upload import session as upload_module


class Catalog(dict):
    uri = "memory://test"

    def __init__(self, metadata=None, access_tags=None):
        super().__init__()
        self.metadata = metadata or {}
        self.access_tags = access_tags

    def create_container(self, key, metadata=None, access_tags=None):
        assert key not in self
        self[key] = Catalog(metadata, access_tags)
        return self[key]

    def replace_metadata(self, metadata):
        self.metadata = metadata

    def __getitem__(self, key):
        if isinstance(key, tuple):
            node = self
            for segment in key:
                node = node[segment]
            return node
        return super().__getitem__(key)


def test_publish_only_complete_revisions(monkeypatch):
    session = UploadSession("memory://test", proposal_id="test")
    session._reader = Catalog()
    smi = session._reader.create_container("smi")
    session._catalog_node = smi.create_container("processed")
    source = smi.create_container("migration").create_container("scan", {"start": {"uid": "scan"}}, [])
    dataset = xr.Dataset({"I": ("q", [0.5])}, coords={"q": [1.]})
    result = SimpleNamespace(uid="scan", merged_iq=dataset, per_frame_qchi={"waxs": dataset})

    def write(parent, ds, key, tags):
        assert parent.access_tags == tags == source.access_tags
        parent[key] = SimpleNamespace(read=lambda **kwargs: ds)

    monkeypatch.setattr(upload_module, "_write_dataset", write)
    assert not session.status("scan")["exists"]
    with pytest.raises(ValueError, match="access tags"):
        session.upload(result)
    assert not session._catalog_node
    source.access_tags = ["proposal", "other-tag"]
    assert session.upload(result).written_keys == ("merged_iq", "per_frame_qchi")
    first = session.status("scan")
    assert first['source_uid'] == result.uid
    assert session.upload(result).skipped
    result.reduction_parameters = {"grid": {"n_q": 1}}
    assert session.upload(result, overwrite="never").skipped

    def fail(parent, ds, key, tags):
        raise RuntimeError("write interrupted")

    monkeypatch.setattr(upload_module, "_write_dataset", fail)
    with pytest.raises(RuntimeError, match="write interrupted"):
        session.upload(result)
    assert session.status("scan") == first
    xr.testing.assert_identical(session.get_per_frame_qchi("scan")["waxs"], dataset)

    monkeypatch.setattr(upload_module, "_write_dataset", write)
    session.upload(result)
    assert session.status("scan")["active_revision"] != first["active_revision"]
    xr.testing.assert_identical(session.get_merged_iq("scan"), dataset)


def test_dataset_access_tags():
    pytest.importorskip("tiled.structures.core")
    from unittest.mock import Mock

    tags = ["proposal-tag", "second-tag"]
    parent = Mock()
    dataset = xr.Dataset({"I": ("q", [0.5])}, coords={"q": [1.]})
    upload_module._write_dataset(parent, dataset, "merged_iq", tags)
    assert parent.create_container.call_args.kwargs["access_tags"] == tags
    variables = parent.create_container.return_value.write_array.call_args_list
    assert {call.kwargs["key"] for call in variables} == {"q", "I"}
    assert all(call.kwargs["access_tags"] == tags for call in variables)


def test_dataset_blocks_upload_one_at_a_time():
    """A chunked variable must not fan its block uploads out over dask threads."""
    pytest.importorskip("tiled.structures.core")
    import threading
    import time
    from unittest.mock import Mock

    import dask.array as da

    lock, live, peak = threading.Lock(), [0], [0]

    def upload(block):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.01)
        with lock:
            live[0] -= 1
        return block

    def write_array(array, **kwargs):
        # What tiled's write_array does with a chunked array.
        array.map_blocks(upload, dtype=array.dtype).compute()

    parent = Mock()
    parent.create_container.return_value.write_array.side_effect = write_array
    dataset = xr.Dataset({"intensity": ("frame", da.zeros(16, chunks=1))})

    upload_module._write_dataset(parent, dataset, "per_frame", ["smi_beamline"])

    assert peak[0] == 1


def test_writer_credentials_are_local_and_host_bound(monkeypatch):
    client = pytest.importorskip("tiled.client")
    from unittest.mock import Mock

    connect = Mock()
    monkeypatch.setattr(client, "from_uri", connect)
    monkeypatch.delenv("TILED_API_KEY", raising=False)
    monkeypatch.delenv("TILED_BLUESKY_WRITING_API_KEY_SMI", raising=False)
    session = UploadSession()
    session._read_root()
    assert "api_key" not in connect.call_args.kwargs
    with pytest.raises(KeyError, match="TILED_BLUESKY_WRITING_API_KEY_SMI"):
        session._connect()
    monkeypatch.setenv("TILED_BLUESKY_WRITING_API_KEY_SMI", "mock-writer-key")
    session._connect()
    assert connect.call_args.kwargs["api_key"] == "mock-writer-key"
    with pytest.raises(ValueError, match="only for"):
        UploadSession("https://example.org")._connect()
