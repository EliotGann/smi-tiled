"""Command-line entry for selected-run analysis; publishing is separate."""

import argparse
import json
from pathlib import Path

from .analysis_io import export_dataset
from .loader import DEFAULT_TILED_URI
from .workflows import reduce_all
from .upload.schema import result_datasets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="+",
        help="scan IDs or run UIDs; multiple inputs form one explicitly chosen series/group",
    )
    parser.add_argument(
        "--technique",
        choices=["transmission", "giwaxs", "gisaxs", "xrr", "nexafs", "cdsaxs"],
    )
    parser.add_argument("--catalog", default="smi/raw")
    parser.add_argument("--uri", default=DEFAULT_TILED_URI)
    parser.add_argument(
        "--frames",
        metavar="START:STOP",
        help="contiguous Python frame slice applied to each run",
    )
    parser.add_argument(
        "--parameters",
        type=Path,
        help="local JSON object of explicit analysis overrides",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new NPZ dataset bundle; default only prints a summary",
    )
    parser.add_argument(
        "--product",
        help="named dataset to export (defaults to analysis, or merged_iq for combined transmission)",
    )
    args = parser.parse_args(argv)
    options = {}
    if args.parameters:
        options = json.loads(args.parameters.read_text())
        if not isinstance(options, dict):
            parser.error("expected a JSON object")
    if args.frames is not None:
        limits = args.frames.split(":")
        if len(limits) != 2:
            parser.error("expected --frames START:STOP")
        try:
            options["frames"] = slice(*(int(v) if v else None for v in limits))
        except ValueError:
            parser.error("frame bounds must be integers")
    from tiled.client import from_uri

    root = from_uri(args.uri, timeout=30.0)
    try:
        catalog = root[args.catalog]
        selected = [int(v) if v.isdecimal() else v for v in args.runs]
        if len(selected) == 1:
            selected = selected[0]
        result = reduce_all(
            selected, catalog=catalog, technique=args.technique, **options
        )
        available = result_datasets(result)
        key = args.product or ("analysis" if "analysis" in available else "merged_iq")
        if key not in available:
            parser.error(
                f"requested dataset unavailable; choose from {list(available)}"
            )
        product = available[key]
        print(product)
        if args.output:
            export_dataset(product, args.output)
    finally:
        root.context.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
