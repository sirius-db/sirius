#!/usr/bin/env bash
# Builds the Substrait reader Sirius embeds as a loadable DuckDB extension, so the CPU
# differential runs translator plans through the same reader as the GPU path, without a GPU.
# The extension is defined in scripts/duckdb-substrait/: the reader sources Sirius compiles
# (cmake/sirius-substrait.cmake) plus a from_substrait table function.
#
#   scripts/build-duckdb-substrait.sh            # configure + build (idempotent)
#   scripts/build-duckdb-substrait.sh --clean    # wipe the build directory first
#
# Output (under .duckdb-substrait/, ignored by git):
#   build/extension/substrait/substrait.duckdb_extension  loadable extension (unsigned)
#
# Both pins follow the repo by default, so a DuckDB or reader update cannot leave this behind:
#   DUCKDB_TAG        v<python-duckdb version in the `check` pixi environment>; a loadable
#                     extension only loads into the exact DuckDB version it was built for
#   SUBSTRAIT_COMMIT  the commit the repo-root `substrait` submodule pins (the v2 reader)
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
WORK="${ROOT}/.duckdb-substrait"
SRC="${WORK}/duckdb"
BUILD="${WORK}/build"
EXT_SRC="${WORK}/substrait"
if [ -z "${DUCKDB_TAG:-}" ]; then
    DUCKDB_TAG="v$(pixi run -e check python -c 'import duckdb; print(duckdb.__version__)')"
fi
SUBSTRAIT_COMMIT="${SUBSTRAIT_COMMIT:-$(git -C "${ROOT}" rev-parse HEAD:substrait)}"
echo "==> DuckDB ${DUCKDB_TAG}, Substrait reader ${SUBSTRAIT_COMMIT}"

if [ "${1:-}" = "--clean" ]; then
    rm -rf "${BUILD}"
fi

mkdir -p "${WORK}"
if [ ! -d "${EXT_SRC}/.git" ]; then
    git init -q "${EXT_SRC}"
    git -C "${EXT_SRC}" remote add origin https://github.com/sirius-db/duckdb-substrait-extension.git
fi
if [ "$(git -C "${EXT_SRC}" rev-parse HEAD 2>/dev/null || true)" != "${SUBSTRAIT_COMMIT}" ]; then
    git -C "${EXT_SRC}" fetch -q --depth=1 origin "${SUBSTRAIT_COMMIT}"
    git -C "${EXT_SRC}" checkout -q --detach "${SUBSTRAIT_COMMIT}"
fi
if [ -d "${SRC}/.git" ] && [ "$(git -C "${SRC}" describe --tags --exact-match 2>/dev/null || true)" != "${DUCKDB_TAG}" ]; then
    echo "==> ${SRC} is not at ${DUCKDB_TAG}; cloning it again"
    rm -rf "${SRC}"
fi
if [ ! -d "${SRC}/.git" ]; then
    echo "==> cloning duckdb ${DUCKDB_TAG} into ${SRC}"
    git clone -q --depth=1 --branch "${DUCKDB_TAG}" https://github.com/duckdb/duckdb.git "${SRC}"
fi

# A build tree configured for another DuckDB or reader starts over.
sources="${DUCKDB_TAG} ${SUBSTRAIT_COMMIT}"
if [ -d "${BUILD}" ] && [ "$(cat "${BUILD}/.sources" 2>/dev/null || true)" != "${sources}" ]; then
    echo "==> ${BUILD} was configured for other sources; wiping it"
    rm -rf "${BUILD}"
fi

# core_functions, parquet, json and icu come from DuckDB's base extension config; substrait is ours.
cat > "${WORK}/extension_config.cmake" <<EOF
duckdb_extension_load(substrait
    SOURCE_DIR ${ROOT}/scripts/duckdb-substrait
    INCLUDE_DIR ${EXT_SRC}/src/include
    EXTENSION_VERSION ${SUBSTRAIT_COMMIT:0:10})
EOF

# DUCKDB_EXPLICIT_VERSION: DuckDB takes its release version from here, not from git, and stamps
# it into the extension; without it a tag checkout builds as a dev version that only the same
# commit's dev build would load.
cmake_args=(
    -S "${SRC}" -B "${BUILD}" -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DDUCKDB_EXPLICIT_VERSION="${DUCKDB_TAG}"
    -DDUCKDB_EXTENSION_CONFIGS="${WORK}/extension_config.cmake"
    -DSUBSTRAIT_READER_DIR="${EXT_SRC}"
    -DBUILD_UNITTESTS=OFF
    -DBUILD_BENCHMARKS=OFF
    -DBUILD_SHELL=OFF
)
if command -v ccache >/dev/null 2>&1; then
    cmake_args+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

echo "==> configuring ${BUILD}"
cmake "${cmake_args[@]}"
echo "${sources}" > "${BUILD}/.sources"
echo "==> building the substrait loadable extension"
cmake --build "${BUILD}" --target substrait_loadable_extension

EXTENSION="${BUILD}/extension/substrait/substrait.duckdb_extension"
echo "==> done: $(ls -la "${EXTENSION}")"
echo "==> loading it into python-duckdb (the check environment)"
pixi run -e check python - "${EXTENSION}" <<'EOF'
import sys

import duckdb

con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{sys.argv[1]}'")
(version,) = con.execute("SELECT version()").fetchone()
(reader,) = con.execute(
    "SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'substrait' AND loaded"
).fetchone()
(functions,) = con.execute("SELECT count(*) FROM duckdb_functions() WHERE function_name = 'from_substrait'").fetchone()
if functions != 1:
    sys.exit("from_substrait is not registered")
print(f"loaded into DuckDB {version}: Substrait reader {reader}, from_substrait registered")
EOF
