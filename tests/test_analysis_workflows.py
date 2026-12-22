"""Scientific invariants and run-level behavior with no facility credentials."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

import smi_tiled as smi
from smi_tiled import loader
from smi_tiled.integrator import _gi_lab_map


class Field:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.dtype = self.values.dtype
        self.reads = []

    def read(self, slice=None):
        self.reads.append(slice)
        return self.values if slice is None else self.values[slice]


class Run(dict):
    def __init__(self, technique, fields, **start):
        super().__init__(primary={"data": {k: Field(v) for k, v in fields.items()}})
        self.metadata = {"start": {"uid": technique, "technique": technique, **start}}


@pytest.fixture(autouse=True)
def clear_caches():
    loader.clear_baseline_cache()
    yield
    loader.clear_baseline_cache()


def test_surveyed_offset_ray_and_projected_area():
    cal = smi.WAXSCalibration(
        sample_distance_mm=280,
        energy_kev=16.1,
        beam_center_row=1,
        beam_center_col=2,
        panel_col_ranges=((0, 5),),
        panel_offsets_deg=(0.0,),
        center_reference="surveyed_detector",
        sample_offset_x_mm=1.5,
        sample_offset_z_mm=-2.0,
        solid_angle_model="panel_normal",
    )
    for angle in (0.0, 20.0, -12.0):
        t = np.deg2rad(angle)
        normal = np.array([-np.sin(t), 0.0, np.cos(t)])
        position = 280 * normal - np.array([1.5, 0.0, -2.0])
        radius = np.linalg.norm(position)
        q = (position / radius - [0, 0, 1]) * 2 * np.pi / cal.wavelength_nm
        detector = smi.MultiPanelArcDetector(
            (3, 5),
            cal.make_panel_specs(),
            wavelength_nm=cal.wavelength_nm,
            sample_distance_mm=280,
            beam_center_px=cal.beam_center_at_angle(angle),
            sample_offset_x_mm=1.5,
            sample_offset_z_mm=-2.0,
            solid_angle_model="panel_normal",
        )
        ds = detector.qmap(angle)
        np.testing.assert_allclose(
            [ds[k][1, 2] for k in ("qx", "qy", "qz")], q, atol=1e-14
        )
        np.testing.assert_allclose(
            ds.solid_angle[1, 2], 0.172**2 * np.dot(position, normal) / radius**3
        )
    assert replace(cal, center_reference="legacy_intercept").beam_center_at_angle(
        20
    ) != cal.beam_center_at_angle(20)


def test_gi_stitch_accepts_negative_counts_signal_and_estimates_known_gain():
    a = xr.DataArray(
        np.array(
            [[[1.0, 2.0, -3.0], [4.0, 5.0, 6.0]], [[2.0, 4.0, -6.0], [8.0, 10.0, 12.0]]]
        ),
        dims=["frame", "qxy", "qz"],
    )
    ds = smi.stitch_maps(a, xr.ones_like(a), normalize=True, min_overlap=3)
    np.testing.assert_allclose(ds.gain, [1.0, 2.0])
    np.testing.assert_allclose(ds.intensity, a[0])
    assert ds.overlap_bins.item() == 5
    with pytest.raises(ValueError, match="connected"):
        smi.stitch_maps(a, xr.zeros_like(a), normalize=True, min_overlap=3)


def test_wrapped_sector_and_weighting():
    ds = xr.Dataset(
        {
            "intensity": (("q", "chi"), [[-2.0, 80.0, 6.0]]),
            "counts": (("q", "chi"), [[1.0, 1.0, 3.0]]),
        },
        coords={"q": [1.0], "chi": [-175.0, 0.0, 175.0]},
    )
    sector = smi.radial_sector(
        ds, [0, 2, 4], azimuth=(165, -165), reference_wavelength_nm=0.1
    )
    np.testing.assert_allclose(sector.intensity, [4.0, np.nan])
    np.testing.assert_equal(sector.weight.values, [4.0, 0.0])
    assert (
        smi.radial_sector(
            ds, [0, 2], azimuth=(165, -165), weighting="bins"
        ).intensity.item()
        == 2.0
    )
    assert (
        smi.azimuthal_profile(ds, [-180, -10, 10, 180], q_range=(0, 2)).intensity.size
        == 3
    )


def test_group_separate_conditions_and_energy_scaling():
    raw = xr.DataArray(np.ones((9, 15)), dims=["r", "c"])
    cal = smi.WAXSCalibration(
        rotation_k=0,
        beam_center_row=4,
        beam_center_col=7,
        panel_col_ranges=((0, 15),),
        panel_offsets_deg=(0.0,),
    )
    exposures = [
        smi.GIExposure(raw, replace(cal, energy_kev=e), 0.0, 1.0, uid="same", frame=i)
        for i, e in enumerate((10.0, 20.0))
    ]
    out = smi.integrate_gi_group(
        exposures, n_qxy=15, n_qz=10, per_frame=True, q_edges=[0, 1, 2]
    )
    assert "intensity" not in out
    np.testing.assert_equal(out.frame_counts.sum(("qxy", "qz")).values, [135, 135])
    np.testing.assert_equal(out.energy_ev.values, [10000, 20000])
    low = _gi_lab_map(cal, (9, 15), 0.0, 10000)
    high = _gi_lab_map(cal, (9, 15), 0.0, 20000)
    np.testing.assert_allclose(np.asarray(high), 2 * np.asarray(low))
    flat = smi.integrate_gisaxs(
        raw,
        distance_mm=5000,
        center_row=4,
        center_col=7,
        energy_ev=16000,
        incidence_deg=0.1,
        valid_mask=np.ones(raw.shape, bool),
        n_qxy=15,
        n_qz=10,
    )
    assert flat.counts.sum().item() == 135


def test_xrr_from_recorded_recipe_matches_explicit_calculation():
    alpha = np.arange(12) / 10
    attenuation = np.repeat([100.0, 1.0], 6)
    truth = np.exp(-alpha)
    raw = truth / attenuation / np.repeat([1.6, 1.0], 6)
    run = Run(
        "xrr",
        {
            "incident_angle": alpha,
            "pil2M_stats1_total": raw,
            "attenuation_attenuation_factor": attenuation,
        },
        beamline_attenuators={"energy_eV": 11000.0},
    )
    ds = smi.reduce_all(run)
    np.testing.assert_allclose(ds.factor, [1.0, 1.6])
    np.testing.assert_allclose(ds.corrected, truth)
    np.testing.assert_allclose(ds.switch_angle, [0.55])
    assert "R" not in ds
    with pytest.raises(ValueError, match="unknown or unrecorded technique"):
        smi.reduce_all(Run("count", {}))


def test_nexafs_slices_detector_and_preserves_duplicate_energy():
    images = np.arange(4 * 1 * 6 * 8).reshape(4, 1, 6, 8)
    energy = [2100, 2110, 2110, 2120]
    run = Run(
        "nexafs",
        {"pil900KW_image": images, "energy_energy": energy},
        analysis_parameters={"roi": [1, 4, 2, 6]},
    )
    ds = smi.reduce_all(run, frames=slice(1, 3))
    np.testing.assert_equal(ds.raw.values, images[1:3, 0, 1:4, 2:6].sum(axis=(1, 2)))
    np.testing.assert_equal(ds.energy.values, [2110, 2110])
    (idx,) = run["primary"]["data"]["pil900KW_image"].reads
    assert idx == (slice(1, 3), slice(None), slice(1, 4), slice(2, 6))
    with pytest.raises(ValueError, match="aggregate repeated"):
        smi.reference_normalize([2110], [1], energy, [1] * 4)


def test_background_export_and_detector_strips(tmp_path):
    img = np.array([[4.0, 1.0], [2.0, 5.0]])
    sub, k = smi.subtract_background(img, np.ones_like(img), region=img == 4)
    assert k == 4 and sub[0, 1] == -3
    r = smi.absorption_spectrum(
        [10.0, 11.0, 12.0],
        [4.0, 5.0, 8.0],
        reference=[2.0, 0.0, 4.0],
        display_scale="max",
    )
    assert np.isnan(r.normalized.values[1])
    np.testing.assert_equal(r.raw.values, [4, 5, 8])
    f = tmp_path / "product.npz"
    smi.export_dataset(r, f)
    xr.testing.assert_identical(r, smi.load_dataset(f))
    with pytest.raises(FileExistsError):
        smi.export_dataset(r, f)
    smi.export_columns(r, tmp_path / "s.txt", ["energy", "raw"])
    np.testing.assert_equal(np.loadtxt(tmp_path / "s.txt")[:, 1], [4.0, 5.0, 8.0])
    np.testing.assert_allclose(smi.detector_linecut(img, column=1, width=1), [1.0, 5.0])
    assert (
        smi.pixel_rows_to_q(
            [5], direct_row=5, pixel_mm=0.172, distance_mm=280, energy_ev=16100
        )[0]
        == 0
    )


def test_cdsaxs_auto_finds_synthetic_second_order(monkeypatch):
    n = 200
    pix = 0.172
    dist = 1000.0
    energy = 16000.0
    pitch = 12.0
    q = (
        4
        * np.pi
        / (1239.841984 / energy)
        * np.sin(0.5 * np.arctan(np.arange(n) * pix / dist))
    )
    expected = 4 * np.pi / pitch
    row = 20 + 500 * np.exp(-0.5 * ((q - expected) / 0.025) ** 2)
    run = Run(
        "cdsaxs",
        {
            "pil2M_image": np.broadcast_to(row, (2, 6, n)),
            "energy_energy": [energy] * 2,
            "stage_phi": [0.0, 0.0],
        },
        analysis_parameters={"pitch_nm": pitch},
    )
    monkeypatch.setattr(
        loader,
        "resolve_saxs_geometry",
        lambda run: SimpleNamespace(
            beam_center_row_px=3.0,
            beam_center_col_px=0.0,
            dist_m=dist / 1000,
            pixel2_m=pix / 1000,
        ),
    )
    ds = smi.reduce_all(run, half_width=2, orders=[2, 100])
    assert ds.success[:, 0].all() and not ds.success[:, 1].any()
    np.testing.assert_allclose(ds.center[:, 0], expected, atol=0.01)


def test_reference_standard_recovers_distance_and_leaves_test_observations_out():
    true = smi.WAXSCalibration(
        sample_distance_mm=280,
        energy_kev=10,
        pixel_size_mm=0.172,
        beam_center_row=5,
        beam_center_col=10,
        panel_col_ranges=((0, 20),),
        panel_offsets_deg=(0.0,),
        center_reference="surveyed_detector",
        sample_offset_x_mm=0.7,
        sample_offset_z_mm=1.2,
    )
    rows = np.array([1, 4, 8, 2, 7, 9])
    cols = np.array([1, 18, 8, 7, 13, 6])
    arc = np.array([0, 5, 20, 20, 0, 5])
    theta = np.radians(arc)
    u = (10 - cols) * 0.172
    rays = np.array(
        [
            u * np.cos(theta) - 280 * np.sin(theta) - 0.7,
            (5 - rows) * 0.172,
            u * np.sin(theta) + 280 * np.cos(theta) - 1.2,
        ]
    ).T
    q = (
        2
        * np.pi
        / true.wavelength_nm
        * np.linalg.norm(
            rays / np.linalg.norm(rays, axis=1)[:, None] - [0, 0, 1], axis=1
        )
    )
    hold = np.array([False, False, False, False, True, True])
    q[hold] += 0.02
    fit, out = smi.check_waxs_standard(
        replace(true, sample_distance_mm=278),
        rotated_shape=(10, 20),
        rows=rows,
        columns=cols,
        arc_deg=arc,
        known_q=q,
        sigma_q=np.full(6, 0.001),
        held_out=hold,
        fit=["sample_distance_mm"],
    )
    assert fit.sample_distance_mm == pytest.approx(280.0, abs=1e-5)
    np.testing.assert_allclose(out.residual[hold], -0.02, atol=1e-7)


def test_gi_public_entry_uses_acquired_frames_not_planned_count(monkeypatch):
    from smi_tiled import integrator

    run = Run("gi", {}, num_points=50, motors=[], sample_name="test_ai5")
    raw = xr.DataArray(
        np.ones((2, 15, 9)),
        dims=("waxs_arc", "row", "col"),
        coords={"waxs_arc": [0.0, 15.0]},
    )

    def load_image(self, uid, **kw):
        assert kw["_run"] is run and kw["indexed"]
        return raw

    monkeypatch.setattr(loader.TiledSMISWAXSLoader, "loadSingleImage", load_image)
    result = integrator.reduce_smi_gi(
        "gi",
        run=run,
        incident_angle_deg=5,
        image_cache_path=None,
        populate_disk_cache=False,
        n_qxy=15,
        n_qz=10,
        waxs_mask={},
        dezinger_threshold=None,
        waxs_cal_overrides={
            "beam_center_col": 7,
            "beam_center_row": 4,
            "panel_col_ranges": ((0, 15),),
            "panel_offsets_deg": (0.0,),
        },
    )
    np.testing.assert_array_equal(result.alpha_i_deg, [5.0, 5.0])
    assert result.q_chi_frames.sizes["frame"] == 2


def test_unscaled_streamed_group_matches_retained_frames():
    raw = xr.DataArray(np.arange(135).reshape(15, 9), dims=["y", "x"])
    cal = smi.WAXSCalibration(
        beam_center_row=4,
        beam_center_col=7,
        panel_col_ranges=((0, 15),),
        panel_offsets_deg=(0.0,),
    )
    frames = [
        smi.GIExposure(raw * k, cal, angle, 0.1)
        for k, angle in [(1, 0.0), (2, 20.0), (3, 0.0)]
    ]
    a = smi.integrate_gi_group(frames, keep_frames=False)
    b = smi.integrate_gi_group(frames)
    assert "frame_intensity" not in a
    xr.testing.assert_identical(a.intensity, b.intensity)
    xr.testing.assert_identical(a.counts, b.counts)


def test_group_spectroscopy_and_peak_diagnostics():
    r1 = Run("nexafs", {"energy_energy": [10.0, 11.0], "channel": [2.0, 6.0]}, uid="a")
    r2 = Run("nexafs", {"energy_energy": [12.0], "channel": [4.0]}, uid="b")
    result = smi.reduce_all(
        [r1, r2], technique="nexafs", field="channel", display_scale="minmax"
    )
    np.testing.assert_array_equal(result.display, [0, 1, 0.5])
    np.testing.assert_equal(result.uid.values, ["a", "a", "b"])
    q = np.linspace(0, 2, 150)
    profiles = np.stack(
        [m * np.exp(-0.5 * ((q - 1) / 0.08) ** 2) + 2 + q for m in [3, 5]]
    )
    result = smi.fit_energy_profiles(
        q, profiles, [10000, 11000], [{"name": "one", "q_min": 0.7, "q_max": 1.3}]
    )
    assert result.success.all()
    np.testing.assert_allclose(result.baseline_slope, 1, atol=1e-6)
    assert result.rmse.max() < 1e-6


def test_scan_id_cli_reads_one_catalog_and_writes_roundtrip(monkeypatch, tmp_path):
    import tiled.client
    from smi_tiled.reduce_cli import main

    selected = Run(
        "nexafs",
        {"energy_energy": [10.0, 11.0], "channel": [2.0, 6.0]},
        uid="a",
        scan_id=123,
        analysis_parameters={"yield_field": "channel"},
    )

    class Catalog:
        def search(self, query):
            assert query.value == [123]
            return self

        def items(self):
            return [("a", selected)]

    closed = []

    class Root(dict):
        context = SimpleNamespace(close=lambda: closed.append(True))

    monkeypatch.setattr(
        tiled.client, "from_uri", lambda *a, **kw: Root({"smi/raw": Catalog()})
    )
    destination = tmp_path / "result.npz"
    assert main(["123", "--frames", "1:2", "--output", str(destination)]) == 0
    assert closed == [True]
    out = smi.load_dataset(destination)
    np.testing.assert_equal(out.raw.values, [6.0])


def test_selected_gi_run_resolves_rotated_geometry_and_refuses_mixed_phi(monkeypatch):
    def fake_load(self, uid, **options):
        geom = SimpleNamespace(
            beam_center_row_px=4,
            beam_center_col_px=7,
            pixel_m=0.000172,
            theta_zero_deg=0,
            sample_offset_x_mm=0,
            sample_offset_z_mm=0,
            panels=[SimpleNamespace(col_start=0, col_end=15, offset_deg=0)],
            rotation_k=3,
        )
        self._loaded_geometry[(uid, "waxs")] = geom
        return xr.DataArray(
            np.ones((1, 15, 9)),
            dims=("waxs_arc", "y", "x"),
            coords={"waxs_arc": [10.0], "incident_angle_deg": ("waxs_arc", [5.0])},
            attrs={"smi_waxs_bsx_per_frame": [0.0]},
        )

    monkeypatch.setattr(loader.TiledSMISWAXSLoader, "loadSingleImage", fake_load)
    opts = dict(arc_deg=10.0, mask=np.ones((9, 15), bool), n_qxy=10, n_qz=15)
    a = Run("giwaxs", {"energy_energy": [10000.0]}, uid="a", sample_name="one_phi00deg")
    b = Run("giwaxs", {"energy_energy": [10000.0]}, uid="b", sample_name="one_phi10deg")
    out = smi.reduce_all(a, **opts)
    assert out.counts.sum() == 135
    assert out.uid.item() == "a"
    with pytest.raises(ValueError, match="phi"):
        smi.reduce_all([a, b], technique="giwaxs", **opts)
    separated = smi.reduce_all([a, b], technique="giwaxs", per_frame=True, **opts)
    assert "intensity" not in separated and separated.sizes["frame"] == 2


def test_legacy_gi_export_reverses_rows_and_scales_q(tmp_path):
    ds = xr.Dataset(
        {
            "intensity": (("qxy", "qz"), [[3.0, 4.0], [5.0, np.nan]]),
            "counts": (("qxy", "qz"), [[1, 1], [1, 0]]),
        },
        coords={"qxy": [1.0, 2.0], "qz": [-3.0, 5.0]},
    )
    path = tmp_path / "map.npz"
    smi.export_gi_npz(ds, path)
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_equal(z["image"], [[4, 0], [3, 5]])
        np.testing.assert_allclose(z["qz"], [-0.3, 0.5])


def test_transmission_subselection_keeps_event_order_and_per_frame_attributes():
    from smi_tiled.integrator import _select_reduction_frames

    run = Run("slice", {"seq_num": [2, 3, 1]})
    raw = xr.DataArray(
        np.arange(18).reshape(3, 2, 3),
        dims=("waxs_arc", "y", "x"),
        coords={"waxs_arc": [0.0, 10.0, 20.0]},
        attrs={
            "smi_energy_per_frame_ev": [15000, 16000, 17000],
            "smi_waxs_bsx_per_frame": [0, 10, 20],
        },
    )
    info = {
        "step_candidates": [{"name": "phi", "values": np.array([10, 20, 0])}],
        "primary_strings": {"label": np.array(["b", "c", "a"])},
    }
    _, sub, metadata = _select_reduction_frames(run, info, None, raw, slice(1, 3))
    assert metadata["source_frame_range"] == (1, 3)
    np.testing.assert_array_equal(metadata["step_candidates"][0]["values"], [10, 20])
    np.testing.assert_array_equal(metadata["primary_strings"]["label"], ["b", "c"])
    np.testing.assert_array_equal(sub, raw[1:])
    assert sub.attrs["smi_energy_per_frame_ev"] == [16000, 17000]
    assert raw.attrs["smi_energy_per_frame_ev"] == [15000, 16000, 17000]


def test_reference_windows_and_measured_center():
    x = np.arange(20) * 0.1
    a = np.repeat([10, 1], 10)
    y = np.exp(-x) / (a * np.repeat([2, 1], 10))
    table = smi.attenuation_table(x, y, a)
    np.testing.assert_allclose(table.factor.sel(level=10), [2] * 3)
    beam = np.zeros((8, 10))
    beam[3, 5:7] = 4
    assert smi.direct_beam_center(beam, region=(1, 7, 3, 9)) == (3.0, 5.5)
    with pytest.raises(ValueError):
        smi.direct_beam_center(beam, region=(0, 2, 0, 2))


def test_saxs_energy_series_uses_per_frame_q_and_mask():
    raw = xr.DataArray(
        np.ones((2, 12, 15)),
        dims=("frame", "y", "x"),
        attrs={
            "dist": 2.0,
            "pixel1": 0.000172,
            "pixel2": 0.000172,
            "poni1": 0.001,
            "poni2": 0.001,
            "energy": 10000.0,
            "wavelength": 1.23984,
            "smi_energy_per_frame_ev": [10000.0, 20000.0],
        },
    )
    out = smi.integrate_saxs(
        raw,
        None,
        n_q=60,
        n_chi=20,
        build_detector_ds=True,
        build_frame_qchi=False,
        dynamic_saxs_kwargs={"aperture": {"enabled": False}},
    )
    q = out["ds"].q_abs
    np.testing.assert_allclose(q[1], 2 * q[0])
    np.testing.assert_equal(out["iq_frames"].counts.sum("q").values, [180, 180])
