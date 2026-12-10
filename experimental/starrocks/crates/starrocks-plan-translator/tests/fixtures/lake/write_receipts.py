"""Encode the scrubbed capture evidence in the public host manifest format."""

import json
from pathlib import Path


def inventory(rows):
    return [{"location": path, "size": size} for path, size, *_ in rows]


def scan(row):
    data = inventory(row["inventory"])
    if row["catalog"] == "file":
        source = {"plain_files": {"immutable": True, "inventory": data, "exact_names": row["names"]}}
    else:
        assert row["catalog"] == "iceberg"
        types = {"boolean": "boolean", "long": "big_int", "int": "integer", "string": "varchar",
                 "float": "float", "double": "double"}
        kinds = {1: "position", 2: "equality"}
        source = {"iceberg": {
            "immutable": True, "snapshot_id": row["snapshot"], "metadata_location": row["metadata"],
            "inventory": data, "sidecars": inventory(row["sidecars"]),
            "delete_kinds": sorted({kinds[content] for _, _, content in row["sidecars"]}),
            "edges": [dict(data_file=data, sidecar=sidecar, sidecar_size=size, target_key=key)
                      for data, sidecar, size, key in row["edges"]],
            "fields": [dict(field_id=field, ty=types[ty], source="physical")
                       for field, _, ty in row["fields"]],
        }}
    return dict(node_id=row["node"], instance=row["instance"], complete_once=True, source=source,
                ranges=[dict(location=path, offset=start, length=size) for path, start, size in row["ranges"]])


def main():
    root = Path(__file__).resolve().parent
    out = root / "receipts"
    out.mkdir(exist_ok=True)
    for name, cell in json.loads((root / "assignments.json").read_text()).items():
        if name.startswith("_") or not cell["wire"]:
            continue
        evidence = cell["evidence"]
        hi, lo, epoch = evidence["ticket"]
        producer = dict(evidence["producer"])
        producer["catalog_kind"] = ("iceberg" if any(s["catalog"] == "iceberg" for s in evidence["scans"])
                                    else "file_table")
        receipt = dict(attempt=dict(query_hi=hi, query_lo=lo, epoch=epoch), producer=producer,
                       members=[dict(instance=m["instance"], address=m["address"],
                                     role="root" if m["result"] else "sender", sends_to=m["receiver"],
                                     exchange_id=m["exchange"], required_services=m["services"])
                                for m in evidence["members"]],
                       scans=[scan(s) for s in evidence["scans"]])
        (out / f"{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
