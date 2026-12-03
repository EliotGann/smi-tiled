"""An allocated but unfilled browser cache must fall back to the real data."""
import h5py
import numpy as np
import pytest

from smi_tiled.loader import _read_cached_images, _read_cached_images_lazy


@pytest.mark.parametrize("reader", [_read_cached_images, _read_cached_images_lazy])
@pytest.mark.parametrize("filled", [[1, 0, 0], [1], [1, 1, 1], None])
def test_browser_completion_marker(tmp_path, reader, filled):
    if reader is _read_cached_images_lazy:
        pytest.importorskip("dask.array")
    path = tmp_path / "cache.h5"
    expected = np.arange(12).reshape(3, 2, 2)
    with h5py.File(path, "w") as h:
        h.create_dataset("images/pil900KW_image", data=expected)
        if filled is not None:
            h.create_dataset("images_filled/pil900KW_image", data=filled)
    result = reader(path, "pil900KW_image")
    if filled is not None and filled != [1, 1, 1]:
        assert result is None
    else:
        np.testing.assert_array_equal(np.asarray(result), expected)
