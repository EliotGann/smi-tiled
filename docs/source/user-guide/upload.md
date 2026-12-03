# Tiled upload

Reduce a source run from `smi/migration` and publish its results to
`smi/processed`. The destination catalog must already exist and the Tiled
workstation must have `TILED_BLUESKY_WRITING_API_KEY_SMI` set, as in the
SMI profile collection. Install the `tiled,upload` extras. Leave `TILED_API_KEY`
unset: reads use your Tiled login, and only the writing client uses the local key.
Each new container, dataset, variable, and coordinate receives the access tags
of the source node in `smi/migration`. Missing tags or a differently tagged
destination group prevent upload. The UID node records `source_uid` and
`source_catalog` so a reduction can be traced to its run.

```python
from smi_tiled.upload import UploadSession

session = UploadSession("https://tiled.nsls2.bnl.gov")
uploaded = session.reduce_and_upload(uid, overwrite="never")
iq = session.get_merged_iq(uid)  # xarray.Dataset, including coordinates
```

For an existing `CombinedReductionResult`, use `session.upload(result)`.
The single-scan CLI uses the same writer:

```bash
smi-upload upload --tiled-uri https://tiled.nsls2.bnl.gov --uid "$uid" --overwrite never
smi-upload status --tiled-uri https://tiled.nsls2.bnl.gov --uid "$uid"
```

## Layout and repeat uploads

Each source UID has a container under the destination catalog (or under
`<catalog>/<proposal_id>` if a grouping was requested). Its metadata holds
the source identity, resolved reduction parameters, reduction hash, timestamp,
and `active_revision`. Under that revision, datasets `merged_iq`,
`merged_qchi`, `per_frame_iq`, and `peak_fits` are written when present.
`per_frame_qchi` and `line_cuts` are groups of datasets. Only reduced
products are published; detector images stay in the source catalog.

`never` skips an already published scan. `if_stale` (the default) skips
when the reduction parameter hash matches. `always` publishes a fresh
revision. `session.status(uid)["exists"]` is true only after a revision
has been completely written. Previous revisions and interrupted attempts
are retained; readers follow the active revision. Batch upload is not implemented.

## Verify on historical scans

From the checkout, `python scripts/validate_processed_upload.py` previews
the destinations. Add `--apply` to reduce and upload scans **1185420**
(WAXS only) and **1185487** (SAXS and WAXS), or `--scan 1185420` to
select just the first one. Each uses its own `smi-tiled-upload-test-<scan>`
group and a 128 × 36 reduction grid. The check compares the stored datasets
against the in-memory results, verifies source provenance and inspects access
tags on the published nodes. It does not replace existing results.

Both scans passed the workstation round-trip on 2026-12-03. Under each
test group the path is `<source_uid>/<active_revision>/<product>`:

| Product | Dimensions | Contents |
| --- | --- | --- |
| `merged_iq` | `q` | Merged I(q), counts, SAXS and WAXS profiles |
| `merged_qchi` | `q, chi` | Merged intensity and counts plus their detector components |
| `per_frame_iq` | `frame, q` | Per-frame I(q) profiles and available frame-indexed scalar fields |
| `per_frame_qchi/<detector>` | `frame, q, chi` | Intensity and counts; `waxs` for 1185420, `saxs` and `waxs` for 1185487 |

Read `active_revision` on the UID node to find the published datasets.
The revision keys are random identifiers: sorting them does not give publication order.
