"""Regressions for late image reads, bin boundaries and separable regridding."""
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from xarray.core import indexing

from smi_tiled import integrator, loader


class ImageNode:
    def __init__(self, data):
        self.data = data
        self.shape = data.shape
        self.dtype = data.dtype
        self.reads = []

    def read(self, *, slice):
        self.reads.append(slice)
        return self.data[slice]


def indexed_image(node):
    return xr.DataArray(xr.Variable(
        ('frame', 'y', 'x'), indexing.LazilyIndexedArray(loader._IndexedDetector(node)),
        fastpath=True,
    ))


@pytest.mark.parametrize('exposures', [None, 1, 3])
def test_indexed_slices_reach_node(exposures):
    shape = (35, 7, 11) if exposures is None else (35, exposures, 7, 11)
    data = np.arange(np.prod(shape), dtype='int32').reshape(shape)
    expected = data if exposures is None else data.mean(axis=1)
    node = ImageNode(data)
    raw = indexed_image(node)
    subset = raw.isel(frame=slice(2, 5), x=slice(3, 6))
    assert not node.reads
    np.testing.assert_array_equal(subset.values, expected[2:5, :, 3:6])
    assert len(node.reads) == 1
    assert node.reads[0][0].indices(35) == (2, 5, 1)
    assert node.reads[0][-1].indices(11) == (3, 6, 1)
    np.testing.assert_array_equal(raw.isel(frame=3).values, expected[3])
    assert raw.dtype == expected.dtype


def test_single_image_cache_and_waxs_shape_do_not_read_twice(tmp_path):
    node = ImageNode(np.ones((1, 619, 1475), dtype='int32'))
    raw = indexed_image(node).assign_coords(frame=[0.])
    with h5py.File(tmp_path / 'cache.h5', 'w') as cache:
        loader._write_image_source(cache, 'detector', raw.variable[0])
        assert cache['detector'].shape == node.shape
    assert len(node.reads) == 1
    node.reads.clear()
    integrator.integrate_waxs(raw, mask_fn=None, n_q=10, n_chi=5, build_detector_ds=False)
    assert len(node.reads) == 1


def test_known_uid_skips_intermediate_catalog_lookups(monkeypatch):
    client = loader.TiledSMISWAXSLoader(catalog='smi/migration')
    root = {'smi/migration/uid': object()}
    monkeypatch.setattr(client, '_get_root_client', lambda: root)
    assert client._get_run('uid') is root['smi/migration/uid']
    with pytest.raises(ValueError, match='does not match'):
        integrator.reduce_smi_combined('different', run=SimpleNamespace(metadata={'start': {'uid': 'uid'}}))


def test_composite_discovery_reuses_detector_and_scalar_table(monkeypatch):
    import tiled.client.composite

    table = pd.DataFrame({'seq_num': [2, 1], 'position': [16., 42.]})
    class DataFrameClient:
        structure_family = 'table'

        def structure(self):
            return SimpleNamespace(columns=table.columns)

        def read(self):
            return table

    detector = SimpleNamespace(structure_family='array')
    class Composite:
        base = {loader.SAXS_IMAGE_FIELD: detector, 'internal': DataFrameClient()}

        def __getitem__(self, name):
            pytest.fail(f'unnecessary composite lookup for {name}')

    class Run:
        metadata = {'start': {'uid': 'composite-reuse'}, 'stop': {'exit_status': 'success'}}
        requests = []

        def __getitem__(self, key):
            self.requests.append(key)
            return Composite()

    monkeypatch.setattr(tiled.client.composite, 'CompositeClient', Composite)
    source = Run()
    selected = loader._ReductionRun(source)
    try:
        info = loader.infer_detectors_and_steps(selected)
        assert info['n_frames'] == 2
        assert loader._get_primary_field_node(selected, loader.SAXS_IMAGE_FIELD) is detector
        np.testing.assert_array_equal(loader._read_scan_axis(selected, 'position'), [42., 16.])
        assert source.requests == ['primary']
    finally:
        loader.clear_baseline_cache()


@pytest.mark.parametrize('split', [1, 2])
def test_masked_histogram_includes_right_edge(split):
    q = np.array([[0, .5, 1], [.25, -.1, 1.1]])
    chi = np.array([[1, 0, 1], [.5, .25, 0]])
    edges = np.array([0, .5, 1])
    image = np.array([[10., np.nan, 3.], [-1., 99., 10.]])
    valid = np.isfinite(image)
    ref = integrator._histogram2d_pixel_split(q, chi, image, valid, edges, edges, split)
    result = integrator._SplitBinPlan(q, chi, edges, edges, split).integrate_frame(image, valid)
    np.testing.assert_allclose(result, ref)


def test_separable_regrid_matches_scipy_with_ties_descending_and_missing_bins():
    q = np.array([2., 1., 0.]); chi = np.array([0., 1.])
    data = np.array([[1., 2.], [3., np.inf], [5., np.nan]])
    a = xr.Dataset({'intensity': (('q', 'chi'), data),
                    'counts': (('q', 'chi'), np.ones_like(data))}, coords={'q': q, 'chi': chi})
    b = a.assign_coords(q=q + 1)
    merged = integrator.merge_q_chi_weighted(a, b, n_q=7, n_chi=3)
    grid = tuple(np.meshgrid(merged.q, merged.chi, indexing='ij'))
    reference = RegularGridInterpolator((q, chi), np.where(np.isfinite(data), data, np.nan),
                                         method='nearest', bounds_error=False, fill_value=np.nan)
    np.testing.assert_array_equal(merged.saxs_intensity.values, reference(grid))
