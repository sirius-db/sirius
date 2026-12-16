#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
pixi=${PIXI_BIN:-$HOME/.pixi/bin/pixi}
if [[ ${1:-} == self-test ]]; then
    exec "$pixi" run python -m unittest discover -s experimental/starrocks/integration/tests -v
fi
exec "$pixi" run --manifest-path experimental/starrocks/pixi.toml bash -c '
    set -euo pipefail
    cd "$1"
    shift
    source experimental/starrocks/scripts/cn-env.sh
    exec python -m experimental.starrocks.integration.harness "$@"
' d6a "$PWD" "$@"
