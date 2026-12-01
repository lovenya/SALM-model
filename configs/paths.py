"""Runtime paths for training and generation.

Defaults retain the Rorqual workspace. Override SALM_* paths before starting a process
on another machine. Manifests belong to SpeechAudioLM; this repo only reads them.
"""

import os
from pathlib import Path

_RUNTIME_ROOT = Path(os.environ.get(
    "SALM_RUNTIME_ROOT", "/scratch/lovenya/salm_migration_clean"
))
SALM_MODEL_REPO_ROOT = Path(__file__).resolve().parents[1]
TTAS_DATASET_ROOT = Path(os.environ.get(
    "SALM_DATASET_ROOT", str(_RUNTIME_ROOT / "datasets/ttas/extracted")
))
_MANIFEST_ROOT = Path(os.environ.get(
    "SALM_MANIFEST_ROOT", str(_RUNTIME_ROOT / "manifests/clean_v2")
))
A2S_MANIFESTS = {
    split: _MANIFEST_ROOT / "a2s" / f"ttas_{split}.jsonl"
    for split in ("train", "val", "test")
}
S2A_MANIFESTS = {
    split: _MANIFEST_ROOT / "s2a" / f"ttas_{split}.jsonl"
    for split in ("train", "val", "test")
}

# Local snapshots avoid network access and do not require Hub refs/main metadata.
HF_HOME = Path(os.environ.get("SALM_HF_HOME", str(_RUNTIME_ROOT / "models/hf_cache")))
AUDIOLDM_PUBLIC_ID = "cvssp/audioldm-s-full-v2"
AUDIOLDM_REVISION = "feeb3d14203495a4b6ac0893cbdedb2159b4819c"
AUDIOLDM_MODEL_PATH = Path(os.environ.get(
    "SALM_AUDIOLDM_PATH", str(
        HF_HOME / "hub/models--cvssp--audioldm-s-full-v2/snapshots" / AUDIOLDM_REVISION
    )
))
AUDIOLDM_MODEL_ID = str(AUDIOLDM_MODEL_PATH)

# AudioLDM's conditioning space uses unfused CLAP; fusion weights are incompatible.
CLAP_PUBLIC_ID = "laion/clap-htsat-unfused"
CLAP_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
CLAP_MODEL_PATH = Path(os.environ.get(
    "SALM_CLAP_PATH", str(
        HF_HOME / "hub/models--laion--clap-htsat-unfused/snapshots" / CLAP_REVISION
    )
))
CLAP_MODEL_ID = str(CLAP_MODEL_PATH)
WHISPER_LARGE_V3_PATH = Path(os.environ.get(
    "SALM_WHISPER_PATH", str(_RUNTIME_ROOT / "models/cascaded/asr/whisper-large-v3")
))

# Optional research backends; the selected AudioLDM pipeline does not load them.
QWEN25_OMNI_3B_PATH = _RUNTIME_ROOT / "models/qwen2.5-omni-3b"
QWEN3_OMNI_30B_INSTRUCT_PATH = _RUNTIME_ROOT / "models/qwen3-omni-30b-a3b-instruct"
AUDIO_OMNI_CODE_ROOT = _RUNTIME_ROOT / "code/Audio-Omni"

# Keep learned weights, caches, and generated media outside the source checkout.
OUTPUTS_ROOT = Path(os.environ.get("SALM_MODEL_OUTPUTS_ROOT", "/scratch/lovenya/salm_model_outputs"))
FEATURES_ROOT = OUTPUTS_ROOT / "features"
FEATURES_CLAP_ROOT = OUTPUTS_ROOT / "features_clap"
RUNS_ROOT = OUTPUTS_ROOT / "runs"
SLURM_LOGS_ROOT = OUTPUTS_ROOT / "logs/slurm"
_LEGACY_RUNS_ROOT = _RUNTIME_ROOT / "salm_model"
TRAIN_VENV = Path(os.environ.get(
    "SALM_TRAIN_ENV", str(_RUNTIME_ROOT / ".venvs/salm-model/salm-train-audioldm-py312")
))


def run_dir(arch: str, run_name: str) -> Path:
    """Canonical run directory, including checkpoints and metadata."""
    return RUNS_ROOT / arch / run_name
