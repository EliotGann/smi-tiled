# Scan loading and cache performance

## Investigation

The following measurements are a baseline for investigating slow processing
of SMI scans. They are not full-scan UI benchmarks. Measurements were taken on
2026-10-27 using the NSLS-II migration catalog, transmission geometry,
`n_q=3000`, and solid-angle correction. Tiled requests were paced at least
0.1 seconds apart and used explicit timeouts. Runs started in separate Python
processes, with raw-image cache lookup and population disabled for the
reduction measurements; times therefore include cold imports and connections.
Server-side and filesystem caches were not controlled or cleared, so repeated
loads may benefit from warming. Request counts are more directly attributable
to the changes than individual wall-clock timings.

| Scan | Data | Reduction measured |
| --- | --- | --- |
| 1185490 | 113 SAXS and 113 WAXS frames | First 3 frames of each detector |
| 1185487 | 35 SAXS and 35 WAXS frames | First 3, then all 35 frames |
| 1185420 | One WAXS frame, no SAXS | Entire scan |

For 1185490, a three-frame reduction took 67.8 seconds wall time. It issued
232 HTTP requests, including 208 metadata/search requests whose individual
durations summed to 48.8 seconds. SAXS and WAXS integration took 2.8 and 2.6
seconds, respectively. SAXS geometry was resolved twice, totaling about 23
seconds in the profile. Request durations can overlap and should not be added
to wall time. The reported `mask_setup` timing also overlaps integration.

The first three frames of 1185487 took 79.2 seconds, including 62.2 seconds
reported as loading and 208 metadata/search requests; a slow table request
contributed to the difference from 1185490. The whole 35-frame reduction took
84.6 seconds, including 46.3 seconds reported as loading, 17.2 seconds SAXS
integration, and 9.5 seconds WAXS integration. To bound memory, the 35-frame
test disabled detector-space output, unlike the default small-scan path.
The entire one-frame WAXS-only scan 1185420 took 27.4 seconds, including
24.4 seconds reported as loading, 1.3 seconds WAXS integration, and 84
metadata/search requests. These measurements include request pacing and are
not directly comparable with unpaced UI wall times.

The 110-column primary scalar table was fetched in one request in 1.05
seconds, while eight separate scalar reads took 1.0–1.6 seconds each. Three
sampled detector frames took 0.61–0.70 seconds per SAXS frame and 0.44–0.57
seconds per WAXS frame. These are small samples, not estimates of bulk transfer
or complete cache population time.

On a missing raw-image cache, `populate_cache` currently reads primary fields
individually and attempts to read non-detector images before checking their
dimensionality. For 1185490 the unrelated OAV stack is about 2.57 GiB
uncompressed. Population also fetches detector arrays separately from the
lazy arrays subsequently used for integration. The full cache-population time
and actual OAV transfer were not measured.

Planned work:

1. Reuse the primary scalar table and discovered field metadata, preserving
   chronological ordering and existing fallbacks for other Tiled layouts.
2. Resolve and reuse detector geometry without repeated metadata lookups.
3. Avoid reading unrelated images and downloading detector stacks twice while
   keeping cache writes memory-bounded and respecting partial-cache markers.
4. Add offline regression tests for request counts, scientific equivalence,
   cache correctness, fallbacks and timing boundaries.
5. Repeat the same paced benchmarks and record before/after results; distinguish
   data transfer, cache writes, integration and display overhead.

## After the changes

The same paced, cache-disabled reduction tests were repeated in fresh Python
processes, with the same parameters and subset sizes. Times vary with server
load and do not include browser display or browser-side result-cache writes.

| Scan and reduction | Before | After | Metadata/search requests before → after |
| --- | ---: | ---: | ---: |
| 1185490, first 3 SAXS + WAXS frames | 67.8 s | 22.2 s | 208 → 53 |
| 1185487, first 3 SAXS + WAXS frames | 79.2 s | 19.5 s | 208 → 53 |
| 1185487, all 35 frames, detector-space output disabled | 84.6 s | 36.5 s | 208 → 53 |
| 1185420, one WAXS frame | 27.4 s | 12.6 s | 84 → 41 |

For 1185490's three-frame subset, a separate run with an initially empty,
isolated raw cache took 22.5 seconds, of which 4.0 seconds were spent
populating the cache. Its merged I(q) fingerprint matched the cache-disabled
run. The test cache contained only the selected subset and was removed after
the test; it was not a full-scan cache benchmark. No full cache-population
before/after comparison was made.

The flat migration layout now reuses the already-read primary scalar table
and field listing; nested layouts retain their original fallback order. Default
detector geometry is reused when there are no geometry overrides. When a new
raw cache is populated, the opened detector sources are written in bounded
blocks and the completed datasets are used by integration. Other camera image
fields are not read by scalar population. The reduction timings now report
`cache_populate` separately and exclude integration and cache time from
`mask_setup`.

## Further request reduction

An additional comparison alternated the previous and optimized loader behavior
in the order previous / optimized / optimized / previous, using a fresh
process for each run. The previous behavior was reproduced by temporarily
re-enabling the old connection, run-lookup, and missing-field probes. Server
caches remained uncontrolled; this ordering reduces, but does not remove,
warming bias. All paired runs produced matching merged I(q) fingerprints.

| Scan and reduction | Metadata/search requests previous → optimized | Wall time previous | Wall time optimized |
| --- | ---: | ---: | ---: |
| 1185420, one WAXS frame | 42 → 25 | 15.2 s, 13.3 s | 9.8 s, 9.3 s |
| 1185490, first 3 SAXS + WAXS frames | 55 → 32 | 19.2 s, 19.2 s | 14.4 s, 14.7 s |

These changes reuse the existing authenticated Tiled context and run object,
and skip missing-field probes when a flattened composite table proves the
field is absent. A complete raw-image cache also avoids opening a dask client;
an incomplete cache still falls back to Tiled.

For 1185420 with its single WAXS image and primary numeric scalars in an
isolated HDF5 cache, a separate alternating comparison of eager versus deferred
dask-client creation reduced metadata/search requests from 50 to 40. Wall
times were 14.9 and 14.9 seconds before, and 13.1 and 12.7 seconds after.
The paired I(q) fingerprints matched. The cache and server state in this
experiment differ from the cache-disabled tests above.

A subsequent alternating test of field-list reuse for that same isolated
cached-image setup reduced metadata/search requests from 40 to 12. Wall times
were 12.4 and 14.0 seconds before, and 6.4 and 8.1 seconds after; I(q)
fingerprints matched. The listing is reused only for flat composite streams;
partial disk caches and nested streams still use the normal fallback paths.

## Efficient Tiled access

- Resolve a known physical path in one lookup: `root['smi', 'migration', uid, 'primary']`.
  From search results, keep the returned run and call `reduce_smi_combined(uid, run=run)`.
  Inlined metadata can make some lookups free; count HTTP responses rather than Python calls.
- Discover a completed composite stream's physical arrays and table columns once per
  reduction. Read the primary scalar table in bulk. A flattened field such as `waxs_arc`
  need not exist at a literal `/primary/waxs_arc` path. Preserve nested-layout fallbacks
  and chronological scalar alignment. Do not retain client objects across user sessions.
- Select before fetching: `node.read(slice=np.s_[:3])`, or use the indexed loader below.
  A Dask slice applied after `node.read()` can compute entire remote chunks. For long
  scans, use bounded, non-overlapping frame blocks. Shape and dtype are metadata;
  computing frame zero to inspect either may download the first server chunk twice.

```python
raw = loader.loadSingleImage(uid, detector="waxs", indexed=True)
first_three = raw.isel({raw.dims[0]: slice(0, 3)}).values
```

In the November 30 audit (client 0.2.23; SMI service 0.2.23rc1), scan 1185490's
three-frame selection transferred 267 MB of images: SAXS `[0:10]`, WAXS `[0:23]`
twice. Giving the selection to Tiled transferred 40.7 MB, once per detector.
On 1185487 (35 frames), avoiding duplicate chunks reduced 682 MB to 475 MB.
These are prototype measurements, not guaranteed wall times. Record request route,
slice, response bytes, retries and elapsed time, excluding login traffic and secrets.
Compare numerical products as well as time. Local replay separates reduction cost
from discovery and pixel transfer; server stalls can dominate even a small response.

For the in-memory q–χ merge, nearest-neighbor indices can be found independently
on the q and χ axes and reused for intensity and counts. On a synthetic 3000 × 360
two-detector grid, the branch implementation took a median 0.027 s versus 0.194 s
for the previous four full-grid interpolations (three calls per implementation,
identical datasets). This is merge time only, not a sevenfold scan speedup.

## Live branch check, December 3

Using Tiled client 0.2.23 and the same selected run for both paths, the
following transmission reductions produced identical fingerprints of the
numeric detector, per-frame and merged datasets (including coordinates).
The reference used whole-stack Dask reads and the earlier histogram, dezinger
and merge algorithms, but already shared the branch's run/metadata handling
and read-free WAXS shape calculation. Login and scan discovery are excluded.

| Scan (frames per detector) | Reduction seconds, reference → branch | HTTP responses | Detector MB |
| --- | ---: | ---: | ---: |
| 1185420 (1 WAXS) | 4.56 → 2.81 | 14 → 9 | 3.65 → 3.65 |
| 1185490 (first 3) | 7.50 → 4.20 | 20 → 10 | 183.06 → 40.67 |
| 1185487 (first 3) | 7.27 → 3.73 | 20 → 10 | 154.89 → 40.67 |
| 1185487 (all 35) | 16.02 → 10.74 | 26 → 16 | 615.87 → 474.54 |

The live primary-stream lookup took four metadata responses when chained from
the root, one with a single path, and one from the run returned by discovery.
Each two-detector branch reduction used three metadata responses, four search
responses and one scalar-table response; detector data accounted for the rest.
One observation per variant, reference first; server caches were uncontrolled.
The benchmark used no raw disk cache and disabled detector-space output for
the 35-frame case. These times do not include browser rendering.
