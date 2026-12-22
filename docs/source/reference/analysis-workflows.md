# From selected runs to analysis products

Use `reduce_all` when you have a scan ID, UID, selected Tiled run or explicit
group. Use the array functions when you already have pixels, scalar data or a
calibration to test. Both routes run locally; a reduction does not publish to
Tiled. The same selected catalog/client can serve an entire notebook session.

```python
from tiled.client import from_uri
from smi_tiled import reduce_all, export_dataset, load_dataset

root = from_uri("https://tiled.nsls2.bnl.gov")
try:
    raw = root["smi/raw"]
    xrr = reduce_all(1201957, catalog=raw, technique="xrr")
    print(xrr[["factor", "switch_angle"]])
    xrr.corrected.plot(x="qz", yscale="log")
finally:
    root.context.close()
```

The equivalent CLI is `smi-reduce 1201957 --technique xrr`. Add `--output
scan1201957.npz` to save a new dataset bundle; `load_dataset(path)` restores
variables, dimensions, coordinates and attributes without pickle. `--frames
0:3` requests a contiguous selection. `--parameters recipe.json` supplies
explicit keyword arguments. Numeric IDs are resolved in a bounded batch search;
ambiguous IDs require UIDs. Install with the `tiled` extra for remote access.
In the examples below, `raw` denotes an open, caller-owned catalog as above.

`reduce_all(run)` uses the recorded technique, measurement type, geometry or
recognized plan name. Scientific fields from `start.analysis_parameters` can
describe the recipe; explicit caller parameters take precedence. Generic
`count` or `scan` cannot identify the intended analysis. Specify a technique
in that case. Neither a detector ROI, grating pitch, sample group, reference
exposure nor a direct-beam normalization can be inferred from image size.

| Technique | Run-level API | Array-level products |
| --- | --- | --- |
| `giwaxs` / `gisaxs` | `reduce_gi_group` / `reduce_all` | `GIExposure`, `integrate_gi_group`, `integrate_gisaxs`, `stitch_maps`, `radial_sector`, `scattering_cake`, `azimuthal_profile` |
| `transmission` | `reduce_transmission` / existing `reduce_smi_combined` | `integrate_saxs`, `integrate_waxs`, `subtract_background`, sector/cake/azimuthal functions, `fit_energy_profiles` |
| `xrr` | `reduce_xrr` | `reflectivity`, `attenuation_crossovers`, `attenuation_table`, `reference_normalize`, `detector_linecut`, `pixel_rows_to_q` |
| `nexafs` | `reduce_nexafs` | `detector_roi`, `absorption_spectrum`, reference interpolation |
| `cdsaxs` | `reduce_cdsaxs` | `detector_strip`, `direct_beam_center`, `diffraction_orders`, `fit_rotation_zero` |

## Reflection geometry and explicit arm groups

```python
import numpy as np
from smi_tiled import reduce_all, radial_sector, azimuthal_profile, scattering_cake

# Two arms of exactly one phi position. Do not mix the six phi positions.
ds = reduce_all([1186191, 1186202], catalog=raw, technique="giwaxs",
                incident_angle_deg=5, n_qxy=1500, n_qz=1501,
                pixel_splitting=2, normalize=True)
sector = radial_sector(ds, np.linspace(0, 60, 2001), azimuth=(0, 60),
                       weighting="bins", reference_wavelength_nm=0.15408)
ds.intensity.transpose("qz", "qxy").plot(x="qxy", y="qz")
```

The example resolves the instrument calibration through the loader. To
replay a historical calibration, pass `calibration=WAXSCalibration(...)`,
`arc_deg`, `energy_ev` or an explicit `GIExposure` per input; do not assume
today's defaults reproduce yesterday's detector placement. Low-level example:

```python
from smi_tiled import GIExposure, WAXSCalibration, integrate_gi_group, integrate_gisaxs

# image0 and image20: 2-D xarray.DataArrays in raw orientation. Set cal from
# the applicable calibration, including the center in rotated coordinates.
cal = WAXSCalibration(sample_distance_mm=280, energy_kev=16.1,
                      beam_center_row=218.6, beam_center_col=314.5,
                      panel_offsets_deg=(-7.47, 0, 7.47))
maps = integrate_gi_group([GIExposure(image0, cal, -0.06, 5, mask0),
                           GIExposure(image20, cal, 19.64, 5, mask20)],
                          pixel_splitting=2, normalize=False)
small_angle = integrate_gisaxs(saxs_pixels, distance_mm=5000, center_row=1108.5,
                               center_col=750.5, energy_ev=16100,
                               incidence_deg=0.1, valid_mask=saxs_valid)
```

`GIExposure.mask` is **True for valid pixels in rotated coordinates**;
`integrate_gisaxs(valid_mask=...)` uses unrotated input pixels. Grouped
detector maps use increasing `qxy,qz` in nm⁻¹, outward-normal positive qz,
and signed in-plane qxy. Positive incidence gives `k_in · n = −k sin α`.
Each exposure has its own arm, wavelength and incidence. Explicit
`(run, frame_index)` pairs select one exposure each. Multiframe runs default
to separate frame maps. `per_frame=True` forbids overlap scaling. To combine
changing incidence or energy intentionally, use `combine_conditions=True`.
`keep_frames=False` avoids retaining frame maps for unnormalized aggregate-only
reductions. Requested per-frame outputs and overlap fitting need memory
proportional to output grid size × number of exposures; batch large surveys
by scientific condition. Never infer grouping from neighboring scan IDs.

With `normalize=False` the aggregate is a contribution-weighted mean, not a
sum or a fit. `normalize=True` estimates multiplicative gains from positive
finite overlap; frame zero is the anchor and intensities are divided by gain.
`scale_method="ratio_of_sums"` weights integrated overlap intensity;
`"median_log"` uses median log ratios. Inspect `gain`, `overlap_bins`,
`log_ratio_mad` and `log_ratio_residual`. Disconnected exposures raise an
error. Negative corrected signal is retained in reductions, not used to fit
positive gains. If the overlap is saturated or contains different specimens,
exclude those pixels or leave the result unscaled.

`radial_sector` on a GI map measures χ from +qz toward +qxy; on a transmission
cake it uses the supplied χ coordinate. Define `azimuth=(lo,hi)` in degrees;
a decreasing interval wraps across ±180°. `weighting="counts"` weights by
detector contributions, `"bins"` by occupied map cells. Empty output bins
have zero support and NaN intensity. Bin-center rebinning is not legacy
split-bounding-box integration. An equivalent 2θ **reference wavelength**
is separate from the acquisition energy. `export_gi_npz(ds,path)` emits
legacy `image,qxy,qz` in Å⁻¹, with descending image rows; `export_columns`
can write named q/2θ/intensity columns. The full dataset bundle retains counts.

## Transmission, background and energy fits

With no sector requested a single transmission run returns the existing
`CombinedReductionResult`. Select a target detector before comparing to a
detector-specific notebook export. The normalized 07 SAXS save cell's sector
is **not** a full circle; match χ conventions before comparing.

```python
profile = reduce_all(run, technique="transmission", target="saxs",
                     q_edges=np.linspace(0.05, 4, 2001), azimuth=(20, 180))
series = reduce_all(run, technique="transmission", target="waxs", per_frame=True,
                    q_edges=np.linspace(0.05, 9, 2001), azimuth=(-80, -40))
```

Accepts `frames=slice(start,stop)` before raw image materialization. A subset
does not populate the full-run raw cache. Multiple inputs may be supplied for
a count-weighted common-grid merge. Use `backgrounds={"saxs": {"run": blank,
"frame": 0, "region": (0,800,0,1475)}}` for a matched dark/blank exposure.
`subtract_background(sample, blank, region=boolean_mask)` returns corrected
pixels and the applied scale. An explicit `scale` replaces region matching.
Detector parameters also accept in-memory backgrounds. Do not truncate negative
values for plotting inside the reduction. Use `fit_energy_profiles(q, I,
energy_ev, peaks, background_range=..., background_fraction=...,
flank_fraction=...)` or pass `peaks` and `fit_options` on the per-frame path.
Peak windows are nm⁻¹. Gaussian/Lorentzian center, amplitude, area, FWHM,
fit baseline, RMSE and success are reported separately from the fluorescence
background. No experiment-specific background fractions are defaults.

## XRR, NEXAFS and CD-SAXS

```python
from smi_tiled import reflectivity, absorption_spectrum, diffraction_orders

xrr = reflectivity(alpha_deg, roi_counts, energy_ev=11000, attenuation=atten,
                   fit_crossovers=True, window_points=3)
xrr = reduce_all(run, technique="xrr", roi_field="pil2M_stats1_total")

spectrum = absorption_spectrum(energy_ev, signal, reference=(ref_energy, ref_signal),
                               display_scale="minmax")
spectrum = reduce_all(run, technique="nexafs", roi=(230,400,500,900),
                      reference_run=reference, display_scale="minmax")

orders = diffraction_orders(strip_profiles, phi_deg, energy_ev=16100, pitch_nm=124,
                            center_col=715, distance_mm=9300, orders=range(2, 11))
orders = reduce_all(run, technique="cdsaxs", pitch_nm=124, phi_field="stage_phi")
```

- **XRR:** preserves raw, nominal (`counts × attenuation`), corrected, qz,
  and absolute `R` only when `direct_beam` is supplied (1 does not physically
  calibrate reflectivity). Fits log intensity on both sides of switches and
  solves a connected set of per-level factors; the final acquired level is
  the default anchor. `reference_level` is a factor value. Inspect residuals
  and compare `attenuation_table(..., windows=(3,5,7))`. `attenuation_field=None`
  supports unattenuated/BDM acquisitions. `bdm_reference=(alpha, intensity)`
  normalizes only over shared support. No interpolation beyond a reference.
- **NEXAFS:** choose a recorded yield `field` or half-open ROI in raw pixel
  coordinates `(r0,r1,c0,c1)`. It averages multiple exposures per event before
  summing ROI pixels. `monitor` and an energy-aligned reference are distinct.
  Preserve repeated measured energies; resolve duplicate energies in an
  interpolated reference explicitly. Min–max display scaling returns a new
  variable and never mutates the quantitative yield.
- **CD-SAXS:** resolves flat SAXS geometry, calibrated energy and phi where
  recorded. Supply a known pitch, a recorded `phi_field` or explicit `phi_deg`
  if a run is ambiguous. `direct_beam_image` and `direct_beam_region` can
  determine a center instead of `center_row,center_col`. `half_width` sets the
  detector row strip. Optional substrate correction takes a dimensionless
  optical depth. `alignment_order` estimates a rotation zero from a peak
  tracked on both sides of zero in the selected scan. `window_max`, fitted
  center and amplitude, and **predicted** qx/qz are different quantities.
  Unsupported/failed order fits are flagged. The library uses the exact
  flat-detector angular mapping; the notebook used a small-angle approximation.

## Testing off-center geometry

`WAXSCalibration(center_reference="surveyed_detector")` uses a fixed arm-pose
datum: the sample displacement enters the outgoing ray, not an additional
arm-dependent center shift. Set `beam_col_per_arc_deg=0` for that limiting
case. `legacy_intercept` retains the historical center update. Model local
+z is downstream, distinct from the beamline's upstream +Z. Do not apply a
sample correction twice to a previously corrected center. For transmission,
`solid_angle_model="panel_normal"` projects pixel area using the rotated panel
normal; `legacy_axial` remains the default for compatibility. Neither option
is a measurement of the installed offsets. Supply independent ring centroids,
known q, uncertainties and withheld observations to `check_waxs_standard`;
it returns a calibration and signed residuals (q, approximate normal-to-ring
pixels, and standardized residual). Fit parameters explicitly; reject a
rank-deficient calibration rather than attributing an arbitrary offset to it.
