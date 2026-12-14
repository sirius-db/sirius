"""Change only the second leaf's field_id in one independently written Spark footer."""

import hashlib
import json
import sys
from pathlib import Path


class Compact:
    def __init__(self, b, at):
        self.b = b
        self.i = at

    def byte(self):
        x = self.b[self.i]
        self.i += 1
        return x

    def varint(self):
        v = 0
        for shift in range(0, 70, 7):
            x = self.byte()
            v |= (x & 127) << shift
            if x < 128:
                return v
        raise ValueError("invalid footer integer")

    def fields(self):
        last = 0
        while (tag := self.byte()) != 0:
            delta = tag >> 4
            last = last + delta if delta else self.varint() >> 1
            yield last, tag & 15

    def skip(self, t):
        if t in (1, 2):
            return
        if t in (4, 5, 6):
            self.varint()
        elif t == 8:
            n = self.varint()
            self.i += n
        elif t == 12:
            for _, child in self.fields():
                self.skip(child)
        elif t == 3:
            self.i += 1
        else:
            raise ValueError(f"unexpected SchemaElement type {t}")


def derive(capture):
    root = capture / "stage2"
    receipt = json.loads((root / "capture/D3-pilot-single/case.json").read_bytes())
    (source,) = [
        i
        for i in receipt["file_inventory"]
        if i["sha256"]
        == "3ad3c14faba639436f74e5cbff2cdbd2f781c5fe03036646fcbb47310f8e3ec8"
    ]
    data = (root / "objects" / source["uri"].split("/", 3)[3]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == source["sha256"]
    assert data[:4] == data[-4:] == b"PAR1"
    c = Compact(data, len(data) - 8 - int.from_bytes(data[-8:-4], "little"))
    edits = []
    for field, kind in c.fields():
        if field != 2:
            c.skip(kind)
            continue
        assert kind == 9 and c.byte() == 0x3C  # list of three SchemaElements
        for _ in range(3):
            name = None
            for member, t in c.fields():
                if member == 4:
                    assert t == 8
                    n = c.varint()
                    name = data[c.i : c.i + n]
                    c.i += n
                elif member == 9 and name == b"payload":
                    assert t == 5 and data[c.i] == 4  # zig-zag encoded id 2
                    edits.append(c.i)
                    c.varint()
                else:
                    c.skip(t)
        break
    (offset,) = edits
    out = Path(__file__).resolve().parent
    (out / "two_ids.parquet").write_bytes(data)
    (out / "duplicate_id.parquet").write_bytes(
        data[:offset] + b"\x02" + data[offset + 1 :]
    )
    # Remove field 9, change the next compact field delta (10 - 6), and fix the footer size.
    assert data[offset - 1 : offset + 2] == b"\x35\x04\x1c"
    footer = int.from_bytes(data[-8:-4], "little")
    (out / "partial.parquet").write_bytes(
        data[: offset - 1]
        + b"\x4c"
        + data[offset + 2 : -8]
        + (footer - 2).to_bytes(4, "little")
        + b"PAR1"
    )


if __name__ == "__main__":
    derive(Path(sys.argv[1]))
