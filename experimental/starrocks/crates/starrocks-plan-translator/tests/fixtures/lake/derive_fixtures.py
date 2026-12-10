"""Derive fixtures from the final capture receipts. Never stage an unredacted file."""

import argparse
import hashlib
import json
import re
import struct
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit


GROUPS = (
    ("", "P1-single P1-default I1-single"),
    ("stage2", "P2-pilot-single I2-pilot-single I3-pilot-single I4-pilot-single "
     "D1-pilot-single D2-pilot-single D3-pilot-single D4-pilot-single "
     "X3-orc-pilot-single P6-pilot-single P7-count-pilot-single "
     "I5-fe-default-single X1-pilot-default"),
    ("stage3", "I0-pilot-default I0-pilot-single P6b-pilot-single"),
)
PROP = {"aws.s3.access_key": "access", "aws.s3.secret_key": "secret",
        "aws.s3.session_token": "token", "aws.s3.endpoint": "endpoint",
        "aws.s3.sts.endpoint": "endpoint", "aws.s3.external_id": "external"}


def load(p):
    return json.loads(p.read_bytes())


def objects(x):
    if isinstance(x, dict):
        yield x
        for value in x.values():
            yield from objects(value)
    elif isinstance(x, list):
        for value in x:
            yield from objects(value)


def uid(value):
    return [value["hi"], value["lo"]]


def scrubber(inputs):
    tokens = {}
    categories = {}

    def add(raw, kind):
        if not raw or raw in tokens:
            return
        n = categories.get(kind, 0) + 1
        categories[kind] = n
        if kind == "endpoint":
            value = f"http://192.0.2.20:{20000 + n}"
        elif kind == "host":
            value = f"192.0.2.{80 + n}"
        else:
            value = f"fixture-{kind}-{n}"
        tokens[raw] = value

    for x in inputs:
        for d in objects(x):
            for k, v in d.items():
                if not isinstance(v, str):
                    continue
                if k in PROP:
                    add(v, PROP[k])
                    if PROP[k] == "endpoint" and v:
                        add(urlsplit(v).hostname, "host")
                if k == "hostname":
                    add(v, "host")
                if k == "address":
                    add(v.rsplit(":", 1)[0], "host")
                for match in re.finditer(r"s3a?://([^/\"'\s]+)", v):
                    add(match[1], "bucket")
    mapping = {k.encode(): v.encode() for k, v in tokens.items()}
    pattern = re.compile(b"|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)))
    return lambda raw: pattern.sub(lambda m: mapping[m[0]], raw), mapping


def rewrite_binary(raw, replace):
    # Binary Thrift strings (including binary blobs) have explicit lengths. Reframe each
    # changed value; keep all original field IDs, unknown fields, container order and tags.
    src = BytesIO(raw)
    out = bytearray()

    def take(n):
        if n < 0 or n > len(raw):
            raise ValueError("invalid binary length")
        b = src.read(n)
        if len(b) != n:
            raise ValueError("short captured value")
        return b

    def copy(n):
        b = take(n)
        out.extend(b)
        return b

    def value(tag):
        if tag in (2, 3, 4, 6, 8, 10):
            copy({2: 1, 3: 1, 4: 8, 6: 2, 8: 4, 10: 8}[tag])
        elif tag == 11:
            b = replace(take(int.from_bytes(take(4), "big", signed=True)))
            out.extend(struct.pack(">I", len(b)))
            out.extend(b)
        elif tag == 12:
            while (child := copy(1)[0]) != 0:
                copy(2)
                value(child)
        elif tag in (13, 14, 15):
            tags = copy(2 if tag == 13 else 1)
            n = int.from_bytes(copy(4), "big", signed=True)
            if not 0 <= n <= len(raw):
                raise ValueError("invalid collection size")
            for _ in range(n):
                for child in tags:
                    value(child)
        else:
            raise ValueError(f"unsupported wire tag: {tag}")

    value(12)
    if src.read(1):
        raise ValueError("trailing capture bytes")
    return bytes(out)


def evidence(stage, directory, c, docs, assignments, inventory):
    settings = c["settings"]
    out = {"names": c.get("columns", []), "dumps": c["dumps"], "members": [], "scans": [],
           "producer": {"fe_build": c["versions"]["fe_commit"],
                        "incremental_scan_ranges": settings["enable_connector_incremental_scan_ranges"],
                        "iceberg_identity_column_optimize": settings["enable_iceberg_identity_column_optimize"]}}
    if not docs:
        out.update(frontend=c["frontend_returned"], instances=c["instances"],
                   explained=c["explained_fragments"])
        return out
    if c.get("id") == "I4":
        out["writer_extra_values"] = [row["extra"] for row in
                                      load(directory.parents[1] / "fixtures/I4-writer-rows.json")]
    q = uid(docs[0]["params"]["query_id"])
    out["ticket"] = [*q, 1]  # fixture ticket, not an epoch actually sent by the FE
    nodes = load(directory / "nodes.json")["compute_nodes"]
    live = [dict(zip(nodes["columns"], r)) for r in nodes["rows"]]
    [cn] = [v for v in live if str(v["Alive"]).lower() == "true"]
    for index, (original, d) in enumerate(zip(c["dumps"], docs, strict=True)):
        ex = d["params"]
        assert q == uid(ex["query_id"])
        instance = uid(ex["fragment_instance_id"])
        dest = ex.get("destinations") or []
        sink = d["fragment"]["output_sink"]
        out["members"].append({"instance": instance, "address": f'{cn["IP"]}:{cn["BrpcPort"]}',
                               "receiver": uid(dest[0]["fragment_instance_id"]) if dest else None,
                               "exchange": (sink.get("stream_sink") or {}).get("dest_node_id"),
                               "services": ["brpc"], "result": bool(sink.get("result_sink"))})
        profile = assignments[Path(original).stem]
        tables = d["desc_tbl"]["table_descriptors"] or []
        for node in d["fragment"]["plan"]["nodes"]:
            h = node.get("hdfs_scan_node")
            if not h:
                continue
            tup = next(t for t in d["desc_tbl"]["tuple_descriptors"] if t["id"] == h["tuple_id"])
            table = next(t for t in tables if t["id"] == tup["table_id"])
            iceberg = table.get("iceberg_table")
            base = (iceberg or table["file_table"])["location"]
            ranges = []
            for entry in profile["hdfs_ranges"]:
                path = entry.get("full_path") or base.rstrip("/") + "/" + entry["relative_path"].lstrip("/")
                ranges.append([path, entry["offset"], entry["length"]])
            slots = [t for t in (d["desc_tbl"]["slot_descriptors"] or [])
                     if t["parent"] == h["tuple_id"] and t["is_materialized"] is not False]
            names = [t["col_name"] for t in slots]
            files = {i["uri"]: i["size"] for i in c["file_inventory"]}
            for path, size in files.items():
                if inventory[path]["size"] != size:
                    raise ValueError("recorded object inventories disagree")
            item = {"fragment": index, "instance": instance, "node": node["node_id"],
                    "names": names, "ranges": ranges, "catalog": "iceberg" if iceberg else "file",
                    "inventory": [], "sidecars": [], "edges": [], "fields": []}
            if iceberg:
                if stage == "":
                    sid, = c["snapshot_ids"]["capture"]
                    assert [sid] == c["snapshot_ids"]["oracle"]
                    matches = {x["metadata_location"] for x in
                               map(json.loads, (directory.parents[1] / "catalog-loads.jsonl").read_text().splitlines())
                               if x["snapshot_id"] == sid and x["name"] == "i1"}
                    metadata, = matches
                    schema = [(1, "id", "long"), (2, "flag", "boolean"), (3, "payload", "string")]
                    manifest = [load(directory.parents[1] / "fixtures/i1-files.json")]
                else:
                    snap = c["snapshot"]
                    sid, metadata = snap["snapshot_id"], snap["metadata_location"]
                    frozen = load(directory.parents[1] / "snapshot-receipt.json")[c["iceberg_table"]]
                    assert frozen["capture"] == frozen["oracle"] and sid in frozen["capture"]
                    assert load(directory / "oracle.json")["snapshot"]["metadata_location"] == metadata
                    meta = snap["metadata"]
                    current = next(s for s in meta["schemas"] if s["schema-id"] == meta["current-schema-id"])
                    schema = [(f["id"], f["name"], f["type"]) for f in current["fields"]]
                    manifest = c["manifest_files"]
                item.update(snapshot=sid, metadata=metadata, fields=schema)
                for m in manifest:
                    path, size, content = m["file_path"], m["file_size_in_bytes"], m["content"]
                    if files.get(path) != size:
                        raise ValueError("snapshot does not match object inventory")
                    if content == 0:
                        item["inventory"].append([path, size])
                    else:
                        item["sidecars"].append([path, size, content])
                        for key in sorted({row["file_path"] for row in inventory[path].get("position_rows", [])}):
                            item["edges"].append([key, path, size, key])
            else:
                item["inventory"] = sorted(files.items())
            out["scans"].append(item)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases, inputs = {}, []
    for stage, names in GROUPS:
        root = args.capture / stage
        inventory_name = "object-inventory.json" if not stage else "object-inventory-after.json"
        ipath = root / inventory_name
        inventory = {i["uri"]: i for i in load(ipath)} if ipath.exists() else {}
        for name in names.split():
            directory = root / "capture" / name
            c = load(directory / "case.json")
            if any(not re.fullmatch(r"fragment-[0-9]+\.txt", n) for n in c["dumps"]):
                raise ValueError("non-original dump")
            paths = [directory / Path(n).with_suffix(".bin") for n in c["dumps"]]
            docs = [load(p.with_suffix(".json")) for p in paths]
            if stage == "stage3" and docs:
                # Stage 3's receipts carry the object's independent inventory and not
                # the earlier assignment-inventory convention.
                inventory = {i["uri"]: i for i in c["file_inventory"]}
                records = {p.stem: {"hdfs_ranges": [v["scan_range"]["hdfs_scan_range"]
                           for vs in d["params"]["per_node_scan_ranges"].values() for v in vs]}
                           for p, d in zip(paths, docs, strict=True)}
            elif docs:
                ci = next(v for v in load(root / "assignment-inventory.json") if v["case"] == name)
                records = {Path(f["file"]).stem: f for f in ci["fragments"]}
            else:
                records = {}
            oracle = evidence(stage, directory, c, docs, records, inventory)
            inputs.extend([docs, oracle])
            cases[name] = (paths, oracle)
    clean, forbidden = scrubber(inputs)
    output = {}
    for name, (paths, oracle) in cases.items():
        wire = []
        for path in paths:
            data = rewrite_binary(path.read_bytes(), clean)
            if any(old in data for old in forbidden):
                raise ValueError("unscrubbed binary string")
            wire.append(data.hex())
        # Replace only string values in evidence, not the structure or any integer.
        meta = json.loads(clean(json.dumps(oracle).encode()))
        output[name] = {"evidence": meta, "wire": wire}
    # A later checkout can audit all fixture files without the capture or cleartext originals.
    output["_forbidden"] = sorted([len(k), hashlib.sha256(k).hexdigest()] for k in forbidden)
    payload = json.dumps(output, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    if any(old in payload for old in forbidden):
        raise ValueError("unscrubbed fixture text")
    args.output.write_bytes(payload)
    print(f"{len(cases)} cases, {sum(len(v[0]) for v in cases.values())} original instances, "
          f"sha256={hashlib.sha256(payload).hexdigest()}")


def audit(directory):
    cases = load(directory / "assignments.json")
    by_length = {}
    for size, digest in cases.pop("_forbidden"):
        by_length.setdefault(size, set()).add(bytes.fromhex(digest))
    blobs = [p.read_bytes() for p in directory.rglob("*") if p.is_file()]
    blobs.extend(bytes.fromhex(x) for c in cases.values() for x in c["wire"])
    for b in blobs:
        for size, digests in by_length.items():
            if any(hashlib.sha256(b[i:i+size]).digest() in digests for i in range(len(b)-size+1)):
                raise ValueError("forbidden capture token in fixture directory")


if __name__ == "__main__":
    if sys.argv[1:] == ["--audit"]:
        audit(Path(__file__).resolve().parent)
    else:
        main()
