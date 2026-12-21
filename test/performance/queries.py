# =============================================================================
# Copyright 2025, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

"""TPC-H query definitions."""

import hashlib
import json
import os
import re
import sys
import tempfile
from decimal import Context, Decimal, InvalidOperation
from pathlib import Path

_QUERY_DIR = Path(__file__).with_name("tpch_queries") / "orig"

# The 22 texts are DuckDB's tpch_queries(): the TPC-H validation parameters, so a run's answers
# compare with expected answers made from the same texts. test_queries.py checks the files
# against tpch_queries() when the tpch extension is installed.
QUERY_SET = "tpch-validation"


def _read_query(path):
    return path.read_text().strip().rstrip(";").rstrip()


QUERIES = {f"q{n}": _read_query(_QUERY_DIR / f"q{n}.sql") for n in range(1, 23)}


_Q11_BASE_FRACTION = Decimal("0.0001")
_Q11_SF1_LITERAL = "0.0001000000"


def normalize_scale_factor(scale_factor):
    """Return a validated Decimal scale factor.

    Sirius also benchmarks non-standard factors such as 50 and 500, so the
    renderer accepts any finite positive value rather than restricting callers
    to the fixed scale factors used for official TPC-H results.
    """
    try:
        sf = Decimal(str(scale_factor))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(
            f"scale factor must be a finite positive number: {scale_factor!r}"
        ) from exc
    if not sf.is_finite() or sf <= 0:
        raise ValueError(
            f"scale factor must be a finite positive number: {scale_factor!r}"
        )
    return sf


def scale_factor_metadata_value(scale_factor):
    """Return a JSON-number representation without turning integral SFs into floats."""
    sf = normalize_scale_factor(scale_factor)
    return int(sf) if sf == sf.to_integral_value() else float(sf)


def q11_fraction(scale_factor):
    """Render Q11's FRACTION, 0.0001 / SF, to 4 significant digits.

    Not qgen's ten decimals: those are 1 % low at SF30000 and 10 % low at SF300000. The
    expected answers above SF1 were made with this rule.
    """
    sf = normalize_scale_factor(scale_factor)
    return format(Context(prec=4).divide(_Q11_BASE_FRACTION, sf), "f")


def queries_for_scale_factor(scale_factor):
    """Return the fixed query set with Q11 rendered for ``scale_factor``."""
    rendered = QUERIES.copy()
    if rendered["q11"].count(_Q11_SF1_LITERAL) != 1:
        raise RuntimeError("Q11's SF1 fraction literal is missing or ambiguous")
    rendered["q11"] = rendered["q11"].replace(
        _Q11_SF1_LITERAL, q11_fraction(scale_factor)
    )
    return rendered


def scale_factor_from_label(label):
    """Return the scale factor that leads a dataset label such as ``100_rg2m``."""
    found = re.match(r"\d+(?:\.\d+)?", str(label))
    if not found:
        raise ValueError(f"scale factor label must start with a number: {label!r}")
    return normalize_scale_factor(found.group(0))


def render_query_files(scale_factor, query_dir=_QUERY_DIR, output_root=None):
    """Write the query files with Q11 rendered for ``scale_factor``; return their folder.

    The shell runners send these files. The folder depends only on the scale factor and the
    texts, so runs share it and nothing removes it.
    """
    sf = normalize_scale_factor(scale_factor)
    fraction = q11_fraction(sf)
    texts = {}
    for source in sorted(Path(query_dir).glob("q*.sql")):
        text = source.read_text()
        if source.name == "q11.sql":
            if text.count(_Q11_SF1_LITERAL) != 1:
                raise RuntimeError(
                    f"{source}: Q11's SF1 fraction literal is missing or ambiguous"
                )
            text = text.replace(_Q11_SF1_LITERAL, fraction)
        texts[source.name] = text
    if output_root is None:
        output_root = os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
            "sirius",
            "tpch-queries",
        )
    # Checkouts with other texts share output_root, so the folder name holds their hash.
    digest = hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()
    out = Path(output_root) / f"sf{sf}-{digest[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        # Several runs can render the same folder at once; each file appears whole.
        with tempfile.NamedTemporaryFile(
            "w", dir=out, delete=False, suffix=".tmp"
        ) as f:
            f.write(text)
        os.replace(f.name, out / name)
    return out


def main(argv):
    if len(argv) != 3 or argv[1] != "render":
        print(
            f"usage: {argv[0]} render <scale_factor or label such as 100_rg2m>",
            file=sys.stderr,
        )
        return 2
    try:
        print(render_query_files(scale_factor_from_label(argv[2])))
    except (ValueError, RuntimeError) as exc:
        print(f"{argv[0]}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
