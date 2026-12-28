#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Generate the opt-in [paimon_append_over_vram] Parquet input on CPU.

For one assigned Linux GPU with at most 16 GiB of memory. Set GPU_UUID to
its UUID and use a fresh directory on a volume with 256 MiB available.
From the repository root with sirius_unittest built and PyArrow with Zstd:

    set -eu
    export CUDA_VISIBLE_DEVICES="$GPU_UUID"
    mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.total --format=csv,noheader,nounits)
    work=$(mktemp -d)
    work=$(cd "$work" && pwd -P)
    pixi run python test/scripts/generate_paimon_wide.py "$work/input" --physical-mib "$mib"
    export SIRIUS_TEST_PAIMON_WIDE_FILE="$work/input/wide.parquet"
    pixi run build/release/test/cpp/sirius_unittest '[paimon_append_over_vram]' -s

The full projection exceeds device capacity and must fail admission. Only
one column is decoded to test allocation failure and recovery, not spilling.
The JSON decoded size excludes masks and scratch. Remove the generated
file and temporary directories after retaining the test output.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import resource
import shutil

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="fresh directory on the approved output volume"
    )
    parser.add_argument(
        "--physical-mib",
        required=True,
        type=int,
        help="nvidia-smi memory.total of the single assigned GPU, in MiB",
    )
    args = parser.parse_args()
    mib = 1 << 20
    # 32 MiB per decoded column leaves room in the 128 MiB test decode budget
    # for 64 MiB workspace, validity and input. Limit scope to the 16 GiB lane.
    rows = 4 * mib
    if not 0 < args.physical_mib <= 16 * 1024:
        parser.error("expected a positive memory.total up to 16384 MiB")
    width = args.physical_mib * mib // (8 * rows) + 2
    out = args.output.resolve()
    cap = 256 * mib
    if shutil.disk_usage(out.parent).free < cap:
        parser.error("insufficient free space")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(
        resource.RLIMIT_FSIZE,
        (cap if soft == resource.RLIM_INFINITY else min(cap, soft), hard),
    )
    out.mkdir()
    path = out / "wide.parquet"
    schema = pa.schema(
        [
            pa.field(
                f"c{i}",
                pa.int64(),
                nullable=False,
                metadata={b"PARQUET:field_id": str(i).encode()},
            )
            for i in range(width)
        ]
    )
    # Share a single 8 MiB vector on the writer. Each on-disk leaf has its
    # own pages. Distinct group values expose dropped or reordered groups.
    # Newer Arrow versions cap rows per page independently of compressed size.
    # Allow one page per constant group, as on older writers without this option.
    page = {}
    if "max_rows_per_page" in inspect.signature(pq.ParquetWriter).parameters:
        page["max_rows_per_page"] = rows // 4
    with pq.ParquetWriter(
        path,
        schema,
        compression="zstd",
        store_schema=False,
        data_page_version="1.0",
        **page,
    ) as writer:
        for group in range(4):
            a = pa.repeat(pa.scalar(group, pa.int64()), rows // 4)
            writer.write_table(
                pa.Table.from_arrays([a] * width, schema=schema), row_group_size=len(a)
            )
    with pq.ParquetFile(path) as reader:
        meta = reader.metadata
        if (meta.num_rows, meta.num_columns, meta.num_row_groups) != (rows, width, 4):
            raise ValueError("unexpected footer")
        for g in range(4):
            rg = meta.row_group(g)
            for i in range(width):
                c = rg.column(i)
                if (
                    c.path_in_schema,
                    c.physical_type,
                    c.num_values,
                    c.statistics.null_count,
                    c.statistics.min,
                    c.statistics.max,
                ) != (f"c{i}", "INT64", rows // 4, 0, g, g):
                    raise ValueError((g, i))
    if path.stat().st_size > mib:
        raise ValueError("input exceeds the fixture compressed budget")
    print(
        json.dumps(
            dict(
                path=str(path),
                pyarrow=pa.__version__,
                page=page,
                rows=rows,
                columns=width,
                encoded=path.stat().st_size,
                decoded=rows * width * 8,
                physical_mib=args.physical_mib,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
