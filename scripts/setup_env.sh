#!/bin/bash
# Create the SALM-model training environment.
#
# Run this on a Rorqual LOGIN NODE (needs internet). Compute jobs remain offline.
#
# The environment and uv cache live on scratch so multi-GB CUDA packages do not
# consume home quota. This script is deliberately non-destructive: an existing
# environment is never removed or silently re-synced.
#
# Usage:
#   bash scripts/setup_env.sh            # create and exact-sync from the reviewed lock

set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="${SALM_RUNTIME_ROOT:-/scratch/lovenya/salm_migration_clean}"
ENV_PATH="${SALM_TRAIN_ENV:-${RUNTIME_ROOT}/.venvs/salm-model/salm-train-audioldm-py312}"
ENV_ROOT="$(dirname -- "${ENV_PATH}")"
LOCK="${REPO}/requirements/salm-train-audioldm-py312.txt"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${RUNTIME_ROOT}/cache/uv}"
# Keep model weights on scratch, not in home.
export HF_HOME="${SALM_HF_HOME:-${RUNTIME_ROOT}/models/hf_cache}"

echo "=== modules ==="
if [[ "${SALM_SKIP_MODULES:-0}" != 1 ]]; then
    module --force purge
    module load StdEnv/2023 gcc/12.3 cuda/12.6 python/3.12.4 scipy-stack/2026a
fi
# Else the caller supplies a compatible Python/CUDA stack for the reviewed lock.
TRAIN_PYTHON="$(uv python find 3.12 --no-python-downloads)"

[[ -f "${LOCK}" ]] || { echo "ERROR: reviewed lock is missing: ${LOCK}" >&2; exit 1; }
[[ ! -e "${ENV_PATH}" ]] || {
    echo "ERROR: ${ENV_PATH} already exists; refusing to alter it." >&2
    echo "Use uv pip check --python ${ENV_PATH}/bin/python for read-only validation." >&2
    exit 1
}

mkdir -p "${ENV_ROOT}"

echo "=== creating ${ENV_PATH} ==="
uv venv --python "${TRAIN_PYTHON}" "${ENV_PATH}"

echo "=== exact sync from reviewed hash-pinned lock ==="
uv pip sync --require-hashes --python "${ENV_PATH}/bin/python" "${LOCK}"
uv pip check --python "${ENV_PATH}/bin/python"

echo "=== verification ==="
uv run --offline --no-project --python "${ENV_PATH}/bin/python" python - <<'PY'
import torch, diffusers, transformers, soundfile, librosa, numpy
print("torch       ", torch.__version__)
print("torchaudio  ", __import__("torchaudio").__version__)
print("diffusers   ", diffusers.__version__)
print("transformers", transformers.__version__)
print("soundfile   ", soundfile.__version__)
print("librosa     ", librosa.__version__)
print("numpy       ", numpy.__version__)
print("cuda avail  ", torch.cuda.is_available())
print("device count", torch.cuda.device_count())
from diffusers import AudioLDMPipeline
print("AudioLDMPipeline importable: OK")
PY

echo
echo "=== done ==="
echo "Activate with:"
echo "  module load StdEnv/2023 gcc/12.3 cuda/12.6 python/3.12.4 scipy-stack/2026a"
echo "  source ${ENV_PATH}/bin/activate"
