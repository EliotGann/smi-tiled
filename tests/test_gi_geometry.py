"""GI grid coverage is a property of all exposures, independent of order."""
import numpy as np
import pytest
import xarray as xr

from smi_tiled.integrator import integrate_waxs_gi, lab_to_sample_frame, WAXSCalibration


def reduce(frames, alpha):
    cal = WAXSCalibration(panel_col_ranges=((0, 5), (5, 10), (10, 15)),
                          beam_center_row=4, beam_center_col=7)
    return integrate_waxs_gi(frames, None, alpha, n_qxy=40, n_qz=30, cal=cal)


def data(angles):
    values = np.arange(len(angles) * 15 * 9).reshape(len(angles), 15, 9)
    return xr.DataArray(values, dims=['frame', 'y', 'x'],
                        coords={'waxs_arc': ('frame', angles)})


def edges(centers):
    half_step = (centers[1] - centers[0]) / 2
    return centers[0] - half_step, centers[-1] + half_step


def test_union_is_order_independent_and_preserves_signal():
    raw = data([0., 20.])
    alpha = np.array([3., 5.])
    result = reduce(raw, alpha)
    reverse = reduce(raw[::-1], alpha[::-1])
    xr.testing.assert_identical(result['summed_ds'], reverse['summed_ds'])
    np.testing.assert_equal(result['frames'], reverse['frames'][::-1])
    np.testing.assert_array_equal(result['q_chi_frames'].waxs_arc.values, [0., 20.])
    np.testing.assert_array_equal(result['q_chi_frames'].incident_angle_deg.values, alpha)
    individual = [reduce(raw[i], alpha[i:i+1]) for i in range(2)]
    for axis in ['qxy_grid', 'qz_grid']:
        individual_edges = [edges(item[axis]) for item in individual]
        np.testing.assert_allclose(edges(result[axis]), (min(e[0] for e in individual_edges),
                                                         max(e[1] for e in individual_edges)))
    ds = result['summed_ds']
    assert ds.counts.sum().item() == raw.size
    np.testing.assert_allclose((ds.intensity * ds.counts).sum().item(), raw.sum().item())


def test_fixed_arm_and_constant_incidence():
    raw = data([12., 12.])
    scalar = reduce(raw, 5.)
    for alpha in ([5.], [5., 5.]):
        xr.testing.assert_identical(scalar['summed_ds'], reduce(raw, alpha)['summed_ds'])
    for i in range(2):
        single = reduce(raw[i], [5.])
        np.testing.assert_equal(single['summed'], scalar['frames'][i])
    with pytest.raises(ValueError, match='incident'):
        reduce(raw, [5., 5., 5.])


@pytest.mark.parametrize('angle_deg', [0., 0.2, 5.])
def test_positive_incidence_specular_ray_is_along_sample_normal(angle_deg):
    # Unit incident wavevector along local +beam; reflected ray at 2*alpha above it.
    angle = np.deg2rad(angle_deg)
    q = lab_to_sample_frame(0., np.sin(2 * angle), np.cos(2 * angle) - 1., angle_deg)
    np.testing.assert_allclose(q, (0., 0., 2 * np.sin(angle)), atol=1e-14)
