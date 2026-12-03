"""Round-trip two historical performance-test scans through smi/processed."""

import argparse
import time

import xarray as xr

from smi_tiled import reduce_smi_combined
from smi_tiled.upload import REDUCED_DATA_KEYS, UploadSession


SCANS = {
    1185420: "f9e1de4f-57d8-44b9-b616-0766911ecc6e",  # one WAXS frame
    1185487: "fca35755-e42b-4d04-9d0b-8d2c57e96702",  # 35 SAXS + WAXS frames
}


def verify_tags(node, expected):
    if set(node.access_tags) != expected:
        raise ValueError(f"Source access tags do not match {node.uri}")
    if node.structure_family == "container":
        for child in node.values():
            time.sleep(0.1)
            verify_tags(child, expected)


def validate(scan_id, apply):
    uid = SCANS[scan_id]
    group = f"smi-tiled-upload-test-{scan_id}"
    print(f"smi/migration/{uid} -> smi/processed/{group}/{uid}", flush=True)
    if not apply:
        return
    session = UploadSession(proposal_id=group)
    reader = session._read_root()
    run = reader["smi", "migration", uid]
    if run.metadata["start"]["scan_id"] != scan_id:
        raise ValueError("Source scan ID does not match the test case")
    result = reduce_smi_combined(uid, run=run, n_q=128, n_chi=36, build_detector_ds=False,
                                 frame_qchi_store=None, image_cache_path=None, populate_disk_cache=False)
    uploaded = session.upload(result, overwrite="never")
    destination = reader["smi", "processed", group]
    scan = destination[uid]
    if scan.metadata["source_uid"] != uid or scan.metadata["source_catalog"] != "smi/migration":
        raise ValueError("Published reduction has incorrect source provenance")
    verify_tags(destination, set(run.access_tags))
    for key in REDUCED_DATA_KEYS:
        expected = getattr(result, key)
        if expected is None:
            continue
        actual = getattr(session, f"get_{key}")(uid)
        if isinstance(expected, dict):
            if expected.keys() != actual.keys():
                raise ValueError(f"Group members differ for {key}")
            for name in expected:
                xr.testing.assert_identical(actual[name], expected[name])
        else:
            xr.testing.assert_identical(actual, expected)
        print(f"{scan_id}: {key} verified", flush=True)
    print(f"{scan_id}: provenance and access tags verified at {uploaded.catalog_url}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Reduce, upload and verify (default: preview)")
    parser.add_argument("--scan", type=int, choices=SCANS, help="Test a single scan (default: both)")
    args = parser.parse_args()
    for scan_id in [args.scan] if args.scan else SCANS:
        validate(scan_id, args.apply)
