"""Uncached energy-scan integration must preserve the cached numerical result."""
import numpy as np
import xarray as xr
from smi_tiled import integrator as I


def test_uncached_energy_scan(monkeypatch):
    class Detector:
        def __init__(self, image_shape, wavelength_nm, **kwargs):
            self.shape = image_shape
            self.wavelength = wavelength_nm

        def qmap(self, theta):
            r, c = np.indices(self.shape)
            qx = (c + 1) / self.wavelength
            qy = (r + 1) / self.wavelength
            return xr.Dataset({
                name: (("row", "col"), values)
                for name, values in dict(qx=qx, qy=qy, qabs=np.hypot(qx, qy),
                                         solid_angle=np.ones(self.shape)).items()
            })

    monkeypatch.setattr(I, "MultiPanelArcDetector", Detector)
    raw = xr.DataArray(np.arange(3 * 8 * 9).reshape(3, 8, 9) + 1.,
                       dims=("waxs_arc", "row", "col"),
                       coords={"waxs_arc": [15., 15., 15.]},
                       attrs={"smi_energy_per_frame_ev": [2450., 2500., 2549.]})
    kwargs = dict(waxs_raw=raw, mask_fn=None, n_q=30, n_chi=20,
                  pixel_splitting=3, build_detector_ds=False,
                  cal=I.WAXSCalibration(rotation_k=0))
    I.clear_geometry_cache()
    cached = I.integrate_waxs(**kwargs, cache_geometry=True)
    I.clear_geometry_cache()
    uncached = I.integrate_waxs(**kwargs, cache_geometry=False)
    xr.testing.assert_allclose(cached["iq_frames"], uncached["iq_frames"])
    xr.testing.assert_allclose(cached["q_chi_frames"], uncached["q_chi_frames"])
    assert np.all(np.any(uncached["iq_frames"]["I"].values > 0, axis=1))
    assert not I._WAXS_GEOMETRY_CACHE
