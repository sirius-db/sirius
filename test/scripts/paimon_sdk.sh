#!/usr/bin/env bash
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
# CPU build and GPU execution run in separate Integration jobs using the same checkout.
set -euo pipefail
phase=$1

probe_descriptor_sdk() {
  local sdk_inc=$1 arrow_inc=$2
  "${CXX:-c++}" -std=c++20 -fsyntax-only -x c++ - -I"$sdk_inc" -I"$arrow_inc" <<'CPP'
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include <arrow/c/abi.h>
#include <paimon/table/source/split_read_descriptor.h>
#include <paimon/utils/special_field_ids.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

void sirius_paimon_descriptor_probe(
  std::unique_ptr<paimon::ReadContext> ctx,
  std::shared_ptr<paimon::Split> const& split,
  paimon::FileReaderCapabilities const& caps,
  paimon::MergeSpec const& spec,
  paimon::FileReadDescriptor const& file)
{
  paimon::Result<std::unique_ptr<paimon::SplitReadDescriptorBuilder>> builder =
    paimon::SplitReadDescriptorBuilder::Create(std::move(ctx));
  paimon::Result<paimon::SplitReadDescriptor> desc = std::move(builder).value()->Build(split, caps);
  paimon::SplitReadDescriptor const& d             = std::move(desc).value();
  paimon::SplitReadDescriptor::ReadType read_type  = d.GetReadType();
  paimon::Result<std::unique_ptr<::ArrowSchema>> read_schema = d.GetReadSchema();
  std::vector<paimon::PartitionValue> const& parts           = d.Partition();
  std::vector<paimon::FileReadDescriptor> const& files       = d.Files();
  paimon::MergeReadInfo const* merge_info                    = d.GetMergeReadInfo();

  paimon::MergeEngine engine                                = spec.GetMergeEngine();
  paimon::Result<std::unique_ptr<::ArrowSchema>> pk_schema  = spec.GetPrimaryKeySchema();
  paimon::Result<std::unique_ptr<::ArrowSchema>> seq_schema = spec.GetSequenceFieldSchema();
  paimon::SortOrder sort_order                              = spec.GetSequenceFieldSortOrder();
  bool ignore_del                                           = spec.IgnoreDelete();
  bool lookup                                               = spec.UseLookupMerge();
  bool has_dv                                               = spec.HasDeletionVector();

  static_assert(std::is_same_v<decltype(paimon::RowSelection::bitmap),
                               std::optional<paimon::RoaringBitmap64>>);
  paimon::SimpleDataFileMeta const& meta                = file.FileMeta();
  std::string const& fmt                                = file.FileFormat();
  paimon::Result<std::unique_ptr<::ArrowSchema>> schema = file.GetFileReadSchema();
  std::vector<paimon::FieldReadInfo> const& mapping     = file.FieldMapping();
  paimon::Predicate const* pred                         = file.GetPushDownPredicate();
  paimon::Result<paimon::RowSelection> selection        = file.ReadRowSelection();
  static_assert(paimon::SpecialFieldIds::SEQUENCE_NUMBER > paimon::SpecialFieldIds::VALUE_KIND &&
                paimon::SpecialFieldIds::VALUE_KIND >
                  paimon::SpecialFieldIds::SYSTEM_FIELD_ID_START);
  (void)read_type;
  (void)read_schema;
  (void)parts;
  (void)files;
  (void)merge_info;
  (void)engine;
  (void)pk_schema;
  (void)seq_schema;
  (void)sort_order;
  (void)ignore_del;
  (void)lookup;
  (void)has_dv;
  (void)meta;
  (void)fmt;
  (void)schema;
  (void)mapping;
  (void)pred;
  (void)selection;
}
CPP
}

if [[ "$phase" == probe-descriptor ]]; then
  [[ $# == 3 ]]
  probe_descriptor_sdk "$2" "$3"
  exit 0
fi

case "$phase" in
  build|test|signed-cpu) ;;
  *) exit 2 ;;
esac
: "${PAIMON_CI_ROOT:?}" "${REPORT_DIR:?}" "${PAIMON_REVISION:?}"
[[ "$phase" == build ]] && mkdir -p -- "$PAIMON_CI_ROOT"
[[ -d "$PAIMON_CI_ROOT" ]]
mkdir -p -- "$REPORT_DIR"
PAIMON_CI_ROOT=$(realpath "$PAIMON_CI_ROOT")
REPORT_DIR=$(realpath "$REPORT_DIR")
bundle="$PAIMON_CI_ROOT/paimon-sdk-runtime.tar"

# Use a fresh Community installation on each runner. A user cache must not
# satisfy the test or affect which signed extension LOAD resolves.
provider_sha=79e70c45fd422c9ce859c6e30797dde739c0c08f2a19fe77950b46cf509e8eed
install_provider() {
  provider_home=$(realpath "$(mktemp -d "$PAIMON_CI_ROOT/provider.XXXXXXXX")")
  export HOME="$provider_home"
  trap 'rm -rf -- "$provider_home"' EXIT
  timeout 180s python -I -c 'import duckdb; duckdb.sql("INSTALL paimon FROM community")'
  local installed=("$HOME"/.duckdb/extensions/*/*/paimon.duckdb_extension)
  [[ ${#installed[@]} == 1 && -f "${installed[0]}" ]]
  export SIRIUS_PAIMON_TEST_EXTENSION="$(realpath "$(dirname "${installed[0]}")")/$(basename "${installed[0]}")"
  local actual
  actual=$(sha256sum "$SIRIUS_PAIMON_TEST_EXTENSION" | cut -d' ' -f1)
  if [[ "$actual" != "$provider_sha" ]]; then
    echo "Community Paimon SHA256 mismatch at $SIRIUS_PAIMON_TEST_EXTENSION: expected $provider_sha, got $actual" >&2
    exit 1
  fi
  sha256sum "$SIRIUS_PAIMON_TEST_EXTENSION"{,.info} > "$REPORT_DIR/provider.sha256"
}

# Determine the required groups from the commit, even in an incomplete checkout.
if [[ "$phase" == build || "$phase" == test ]]; then
  data=test/cpp/integration/data
  planning="$data/paimon_planning"
  planner=(
    cmake/sirius-paimon.cmake
    src/op/scan/paimon/paimon_append_plan.cpp
    test/cpp/scan/test_paimon_append_plan.cpp
  )
  native=$(git ls-tree -r --name-only HEAD -- "${planner[@]}" "$planning")
  warehouse="$data/paimon_conformance/warehouse"
  keyed_root="$data/paimon_keyed"
  keyed="$keyed_root/tpch.db"
  configs=(test/cpp/scan/memory.yaml test/cpp/integration/integration{,-2gpu}.yaml)
  sql=(src/planner/paimon_sql.{hpp,cpp})
  session=$(git ls-tree -r --name-only HEAD -- "${sql[@]}")
  inputs=("$warehouse")
  # Only the full profile enables the DV and MOR retry readers. Check their
  # fixed input names even if both jobs checked out the same incomplete tree.
  if [[ ${PAIMON_NATIVE:-0} == 1 ]]; then
    scan=test/cpp/scan/data/paimon
    retry_files=("$scan"/{dv-a,dv-b,dv-1536-1,dv-1792-1,dv-1792-8,mor-a,mor-b}.parquet)
    git ls-files --error-unmatch -- "${retry_files[@]}" >/dev/null
    for file in "${retry_files[@]}"; do
      if [[ ! -f "$file" || -L "$file" ]]; then
        echo "Expected regular scan fixture: $file" >&2
        exit 1
      fi
    done
    inputs+=("$scan")
  fi
  changes=$(git status --porcelain --untracked-files=all -- "${sql[@]}" src/transparent/plan_source_policy.hpp "${planner[@]}" "$planning" "${inputs[@]}" "$keyed_root" "${configs[@]}")
  if [[ -n "$changes" ]]; then
    printf 'Unexpected SDK checkout changes:\n%s\n' "$changes" >&2
    exit 1
  fi
  if [[ -n "$native" ]]; then
    # Planning reads metadata, so even a missing Parquet file can go unnoticed.
    git ls-files --error-unmatch -- "${planner[@]}" >/dev/null
    for table in "$planning/plain.db"/{uncompressed,zstd}; do
      git ls-files --error-unmatch -- "$table"/{schema/schema-0,snapshot/snapshot-1} \
        "$table/bucket-0/data-*.parquet" "$table/manifest/manifest-[0-9a-f]*-0" \
        "$table/manifest/manifest-list-*-0" "$table/manifest/manifest-list-*-1" >/dev/null
    done
    inputs+=("$planning")
  fi
  if [[ ${PAIMON_NATIVE:-0} == 1 || -n "$(git ls-tree -r --name-only HEAD -- "$keyed_root")" ]]; then
    git ls-files --error-unmatch -- "$keyed_root/manifest.sha256" "$keyed_root/README.md" >/dev/null
    for table in "$keyed"/{history,groups,mor}; do
      git ls-files --error-unmatch -- "$table"/{schema/schema-0,snapshot/EARLIEST,snapshot/LATEST} \
        "$table"/bucket-*/data-*.parquet "$table"/manifest/manifest-* >/dev/null
    done
    git ls-files --error-unmatch -- "$keyed"/history/snapshot/snapshot-{1,2,3,4,5,6} \
      "$keyed"/{groups,mor}/snapshot/snapshot-{1,2,3,4} \
      "$keyed/groups/index/index-"* "$keyed/groups/manifest/index-manifest-"* \
      "$keyed/history/index/index-"* "$keyed/history/manifest/index-manifest-"* >/dev/null
    (
      cd "$keyed_root"
      sha256sum --check manifest.sha256 >/dev/null
    )
    inputs+=("$keyed_root")
  fi
  git ls-files --error-unmatch -z -- "${inputs[@]}" | xargs -0 sha256sum > "$REPORT_DIR/fixtures.sha256"
  sha256sum "${configs[@]}" >> "$REPORT_DIR/fixtures.sha256"
fi

if [[ "$phase" == signed-cpu ]]; then
  install_provider
  corpus=test/cpp/integration/data/paimon_conformance
  host="$PAIMON_CI_ROOT/sirius-build/test/cpp/sirius_extension_host"
  export SIRIUS_METADATA_TEST_WAREHOUSE="$(realpath "$corpus/warehouse")"
  SIRIUS_DISABLE=1 python "$corpus/run_e2e.py" --group signed-cpu \
    --binary "$host" --sha256 "$(sha256sum "$host" | cut -d' ' -f1)" \
    --provider-sha256 "$provider_sha" --output "$REPORT_DIR/signed-cpu"
elif [[ "$phase" == build ]]; then
  # Cross-compile for the Integration T4 unless a different target is requested.
  arch=${SIRIUS_PAIMON_CUDA_ARCH-75}
  [[ "$arch" =~ ^[1-9][0-9]+$ ]] || { echo "Expected a numeric CUDA architecture" >&2; exit 2; }
  sdk_source="$PAIMON_CI_ROOT/source"
  sdk_build="$PAIMON_CI_ROOT/sdk-build"
  sdk_prefix="$PAIMON_CI_ROOT/install"
  # Paimon's bundled dependency patch checks run lsdiff during configure.
  if ! command -v lsdiff >/dev/null 2>&1; then
    sdk_tools="$PAIMON_CI_ROOT/tools"
    patchutils="$PAIMON_CI_ROOT/patchutils.deb"
    curl --fail --silent --show-error --location --retry 3 --max-time 60 \
      https://archive.ubuntu.com/ubuntu/pool/main/p/patchutils/patchutils_0.4.2-1build3_amd64.deb \
      --output "$patchutils"
    printf '%s  %s\n' 412c012d534db9c654bca7858f28962c58e9e8210062dfd0e429ea6f66b61339 "$patchutils" \
      | sha256sum --check -
    dpkg-deb --extract "$patchutils" "$sdk_tools"
    export PATH="$sdk_tools/usr/bin:$PATH"
  fi
  lsdiff --version | tee "$REPORT_DIR/lsdiff-version.txt"
  git init "$sdk_source"
  git -C "$sdk_source" fetch --depth=1 https://github.com/apache/paimon-cpp.git "$PAIMON_REVISION"
  git -C "$sdk_source" checkout --detach FETCH_HEAD
  test "$(git -C "$sdk_source" rev-parse HEAD)" = "$PAIMON_REVISION"
  grep -Fx 'PAIMON_ARROW_BUILD_VERSION=26.0.1' "$sdk_source/third_party/versions.txt"
  features=()
  # The planner probes descriptor headers even without native SQL routing.
  if [[ -n "$native" ]]; then
    features+=(-DSIRIUS_PAIMON_ARROW_INCLUDE_DIR="$sdk_build/arrow_ep-install/include")
  fi
  if [[ ${PAIMON_NATIVE:-0} == 1 ]]; then
    test -n "$native" && test -n "$session" || exit 1
    features+=(-DSIRIUS_PAIMON_NATIVE_SCAN=ON -DSIRIUS_PAIMON_DV=ON -DSIRIUS_PAIMON_MOR=ON)
  fi
  cp "$sdk_source/third_party/versions.txt" "$REPORT_DIR/sdk-versions.txt"
  # Allow the pinned pre-CMake-4 dependency recipes to configure under Pixi's CMake.
  export CMAKE_POLICY_VERSION_MINIMUM=3.5
  cmake -S "$sdk_source" -B "$sdk_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$sdk_prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib -DPAIMON_DEPENDENCY_SOURCE=BUNDLED \
    -DPAIMON_BUILD_SHARED=ON -DPAIMON_BUILD_STATIC=OFF -DPAIMON_BUILD_TESTS=OFF \
    -DPAIMON_USE_CXX11_ABI=ON -DPAIMON_ENABLE_AVRO=ON -DPAIMON_ENABLE_ORC=OFF \
    -DPAIMON_ENABLE_OSS=OFF -DPAIMON_ENABLE_S3=OFF -DPAIMON_ENABLE_REST=OFF \
    2>&1 | tee "$REPORT_DIR/sdk-configure.log"
  grep -Fx 'PAIMON_USE_CXX11_ABI:BOOL=ON' "$sdk_build/CMakeCache.txt"
  cmake --build "$sdk_build" 2>&1 | tee "$REPORT_DIR/sdk-build.log"
  cmake --install "$sdk_build" 2>&1 | tee "$REPORT_DIR/sdk-install.log"
  # The pinned SDK contract also applies to standalone builds.
  probe_descriptor_sdk "$sdk_prefix/include" "$sdk_build/arrow_ep-install/include"
  sha256sum "$sdk_prefix/lib/"{libpaimon,libpaimon_local_file_system,libpaimon_avro_file_format,libpaimon_parquet_file_format}.so \
    "$sdk_build/arrow_ep-install/include/arrow/c/abi.h" | tee "$REPORT_DIR/sdk.sha256"
  export LD_LIBRARY_PATH="$sdk_prefix/lib:$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  sirius_build="$PAIMON_CI_ROOT/sirius-build"
  sdk_lib="$PAIMON_CI_ROOT/install/lib"
  cmake --preset release -B "$sirius_build" "${features[@]}" \
    -DSIRIUS_DUCKDB_SOURCE_DIR="$PWD/duckdb" -DSIRIUS_TPCH_HAVOC=OFF \
    -DCMAKE_CUDA_ARCHITECTURES:STRING="$arch" \
    -DSIRIUS_BUILD_TESTS=ON -DSIRIUS_ENABLE_PAIMON_SDK:BOOL=ON -DPaimon_DIR="$sdk_lib/cmake/Paimon" \
    2>&1 | tee "$REPORT_DIR/sirius-configure.log"
  grep -Fx 'SIRIUS_ENABLE_PAIMON_SDK:BOOL=ON' "$sirius_build/CMakeCache.txt"
  grep -Fx "CMAKE_CUDA_ARCHITECTURES:STRING=$arch" "$sirius_build/CMakeCache.txt" \
    | tee -a "$REPORT_DIR/build-revisions.txt"
  cmake --build "$sirius_build" --target sirius_unittest 2>&1 | tee "$REPORT_DIR/sirius-build.log"
  runtime="$PAIMON_CI_ROOT/runtime"
  mkdir -p "$runtime/bin" "$runtime/lib"
  cp "$REPORT_DIR/fixtures.sha256" "$runtime/"
  cp "$PAIMON_CI_ROOT/sirius-build/test/cpp/sirius_unittest" "$runtime/bin/"
  cp -L "$PAIMON_CI_ROOT/install/lib/"{libpaimon,libpaimon_local_file_system,libpaimon_avro_file_format,libpaimon_parquet_file_format}.so "$runtime/lib/"
  (
    cd "$runtime"
    git -C "$GITHUB_WORKSPACE" rev-parse HEAD > sirius-revision.txt
    printf '%s\n' "$PAIMON_REVISION" > paimon-revision.txt
    sha256sum bin/sirius_unittest lib/*.so sirius-revision.txt paimon-revision.txt > runtime.sha256
    if [[ -n "$native" ]]; then
      touch physical-read-plan
      sha256sum physical-read-plan >> runtime.sha256
    fi
    if [[ ${PAIMON_NATIVE:-0} == 1 ]]; then
      test -f "$REPORT_DIR/build-revisions.txt"
      cp "$REPORT_DIR/build-revisions.txt" build-revisions.txt
      for flag in NATIVE_SCAN DV MOR; do
        grep -Fx "SIRIUS_PAIMON_$flag:BOOL=ON" "$sirius_build/CMakeCache.txt"
      done
      checkout=$(cat sirius-revision.txt)
      duckdb=$(git -C "$GITHUB_WORKSPACE/duckdb" rev-parse HEAD)
      test "$duckdb" = "$(git -C "$GITHUB_WORKSPACE" rev-parse HEAD:duckdb)"
      python - "$checkout" "$duckdb" "$PAIMON_REVISION" > descriptor-revisions.json <<'PY'
import json
import os
import sys

checkout, duckdb, paimon_sdk = sys.argv[1:4]
event_name = os.environ.get("GITHUB_EVENT_NAME", "")
if event_name in ("workflow_dispatch", "schedule"):
    base = head = checkout
elif event_name in ("pull_request", "push"):
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as stream:
        event = json.load(stream)
    if event_name == "pull_request":
        base = event["pull_request"]["base"]["sha"]
        head = event["pull_request"]["head"]["sha"]
    else:
        base, head = event["before"], checkout
else:
    raise SystemExit(f"Unsupported CI qualification event: {event_name}")
print(
    json.dumps(
        {
            "base": base,
            "head": head,
            "checkout": checkout,
            "sirius": checkout,
            "duckdb": duckdb,
            "paimon_sdk": paimon_sdk,
        }
    )
)
PY
      sha256sum build-revisions.txt descriptor-revisions.json >> runtime.sha256
    fi
    cp runtime.sha256 "$REPORT_DIR/"
    tar -cf "$bundle" .
  )
  echo "paimon_sha=$(sha256sum "$bundle" | cut -d' ' -f1)" >> "$GITHUB_OUTPUT"
elif [[ "$phase" == test ]]; then
  runtime="$PAIMON_CI_ROOT/runtime"
  mkdir "$runtime"
  [[ "$RUNTIME_SHA" =~ ^[a-f0-9]{64}$ ]]
  printf '%s  %s\n' "$RUNTIME_SHA" "$bundle" | sha256sum --check -
  tar -xf "$bundle" -C "$runtime"
  # Recompute the complete inventory so a truncated manifest cannot pass.
  cmp "$runtime/fixtures.sha256" "$REPORT_DIR/fixtures.sha256"
  unset SIRIUS_TEST_SHARED_CONFIG_OVERRIDE SIRIUS_TEST_INTEGRATION_CONFIG
  cp "$runtime/"{runtime.sha256,sirius-revision.txt,paimon-revision.txt} "$REPORT_DIR/"
  (
    cd "$runtime"
    sha256sum --check runtime.sha256
  )
  test "$(cat "$runtime/sirius-revision.txt")" = "$(git rev-parse HEAD)"
  test "$(cat "$runtime/paimon-revision.txt")" = "$PAIMON_REVISION"

  # Resolve fixtures in the checkout whose inventory just matched the build.
  SIRIUS_TEST_PROJECT_ROOT=$(pwd -P)
  export SIRIUS_TEST_PROJECT_ROOT
  executable="$runtime/bin/sirius_unittest"
  export SIRIUS_TEST_PAIMON_SDK_LIB_DIR="$runtime/lib"
  export LD_LIBRARY_PATH="$runtime/lib:$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  ldd "$executable" > "$REPORT_DIR/sirius-loader.txt"
  awk -v expected="$runtime/lib/libpaimon.so" '
    $1 == "libpaimon.so" && $3 == expected { found = 1 }
    /not found/ { missing = 1 }
    END { exit !found || missing }
  ' "$REPORT_DIR/sirius-loader.txt"
  # The stock controls are independently buildable before the optional
  # planner lands. Never infer the required groups from the binary listing.
  args=("$executable" "$REPORT_DIR/cases")
  if [[ -z "$native" ]]; then
    args+=(--stock-controls)
  fi
  if [[ -n "$session" ]]; then
    git ls-files --error-unmatch -- "${sql[@]}" >/dev/null
    args+=(--sql-policy session)
    install_provider
  elif git grep -q -F '[paimon_sql_policy]' HEAD -- test/cpp/transparent/test_plan_source_policy.cpp; then
    args+=(--sql-policy bound)
    install_provider
  else
    test "$?" = 1
    echo "SQL policy and signed joins: NOT RUN (no bound-scan veto)"
  fi
  if [[ ${PAIMON_NATIVE:-0} == 1 ]]; then
    test -n "$session"
    test -f "$runtime/physical-read-plan"
    # Bind the child to the same inventory checked above, even on a reused runner.
    SIRIUS_PAIMON_KEYED_DB=$(realpath "$keyed")
    export SIRIUS_PAIMON_KEYED_DB
    args+=(--read-plan --descriptor-revisions "$runtime/descriptor-revisions.json")
    if [[ -f "$runtime/build-revisions.txt" ]]; then
      args+=(--ci-build-revisions "$runtime/build-revisions.txt")
    fi
  elif [[ -n "$native" ]]; then
    test -f "$runtime/physical-read-plan"
    args+=(--planner-read-plan)
  fi
  # These component tests also build before native SQL is available.
  # Select from production sources, never from the test binary or test files.
  if [[ ${PAIMON_NATIVE:-0} != 1 ]]; then
    for component in append:append_decoder dv:deletion_visibility mor:deduplicate; do
      linked_source=$(git ls-tree HEAD -- "src/op/scan/paimon/${component#*:}.cpp")
      if [[ -n "$linked_source" ]]; then
        args+=(--component "${component%:*}")
      fi
    done
  fi
  if [[ -n ${provider_home:-} ]]; then
    args+=(--provider-sha256 "$provider_sha")
  fi
  python test/scripts/run_paimon_sdk_tests.py "${args[@]}" \
    2>&1 | tee "$REPORT_DIR/tests.log"
  if [[ -n ${provider_home:-} ]]; then
    sha256sum --check "$REPORT_DIR/provider.sha256"
  fi
  (
    cd "$runtime"
    sha256sum --check runtime.sha256
  )
else
  exit 2
fi
