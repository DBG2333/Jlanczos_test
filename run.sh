#!/usr/bin/env bash
# Relocatable launcher for fem_ENG_SCALE_C1_wingbox_1m_cuda_logview bundle.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# LD_LIBRARY_PATH is optional now (RUNPATH=$ORIGIN/../runtime/lib), but keep it
# so nested dlopen and tools that ignore RUNPATH still see bundled libs.
export LD_LIBRARY_PATH="${ROOT}/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 "${ROOT}/run_params.py" "$@"
