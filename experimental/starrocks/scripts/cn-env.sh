#!/usr/bin/env bash
# Source inside the StarRocks Pixi environment. Do not inherit survey-only mode.
_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
export LD_LIBRARY_PATH="${SIRIUS_BUILD_DIR:-$_root/build/release}:$_root/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NO_COLOR=1
unset SIRIUS_CN_TRANSLATE_ONLY _root
