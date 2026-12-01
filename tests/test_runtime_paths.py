"""Runtime relocation must preserve split identities and pinned model revisions."""

import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "configs/paths.py"


def load_paths(**settings):
    environment = {key: value for key, value in os.environ.items() if not key.startswith("SALM_")}
    environment.update(settings)
    with patch.dict(os.environ, environment, clear=True):
        spec = importlib.util.spec_from_file_location("runtime_paths", SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class RuntimePathsTests(unittest.TestCase):
    def test_existing_workspace_defaults_still_resolve(self):
        paths = load_paths()
        self.assertEqual(str(paths.TTAS_DATASET_ROOT),
            "/scratch/lovenya/salm_migration_clean/datasets/ttas/extracted")
        self.assertEqual(str(paths.OUTPUTS_ROOT), "/scratch/lovenya/salm_model_outputs")
        self.assertEqual(str(paths.TRAIN_VENV),
            "/scratch/lovenya/salm_migration_clean/.venvs/salm-model/salm-train-audioldm-py312")

    def test_runtime_relocation_keeps_exact_snapshot_revisions(self):
        paths = load_paths(SALM_RUNTIME_ROOT="/new/runtime")
        self.assertEqual(paths.AUDIOLDM_MODEL_PATH.name, paths.AUDIOLDM_REVISION)
        self.assertEqual(paths.CLAP_MODEL_PATH.name, paths.CLAP_REVISION)
        self.assertTrue(paths.AUDIOLDM_MODEL_PATH.is_relative_to("/new/runtime"))
        self.assertTrue(paths.WHISPER_LARGE_V3_PATH.is_relative_to("/new/runtime"))

    def test_split_paths_stay_direction_specific(self):
        paths = load_paths(SALM_MANIFEST_ROOT="/exact/splits")
        self.assertEqual(paths.A2S_MANIFESTS["test"], Path("/exact/splits/a2s/ttas_test.jsonl"))
        self.assertEqual(paths.S2A_MANIFESTS["test"], Path("/exact/splits/s2a/ttas_test.jsonl"))
        self.assertEqual(set(paths.A2S_MANIFESTS), {"train", "val", "test"})

    def test_explicit_assets_and_outputs_take_precedence(self):
        paths = load_paths(SALM_RUNTIME_ROOT="/new/runtime", SALM_DATASET_ROOT="/media/ttas",
            SALM_AUDIOLDM_PATH="/weights/audioldm", SALM_CLAP_PATH="/weights/clap",
            SALM_WHISPER_PATH="/weights/whisper", SALM_MODEL_OUTPUTS_ROOT="/runs/salm",
            SALM_TRAIN_ENV="/envs/salm")
        self.assertEqual(paths.TTAS_DATASET_ROOT, Path("/media/ttas"))
        self.assertEqual(paths.AUDIOLDM_MODEL_ID, "/weights/audioldm")
        self.assertEqual(paths.CLAP_MODEL_ID, "/weights/clap")
        self.assertEqual(paths.WHISPER_LARGE_V3_PATH, Path("/weights/whisper"))
        self.assertEqual(paths.run_dir("architecture", "trial"), Path("/runs/salm/runs/architecture/trial"))
        self.assertEqual(paths.TRAIN_VENV, Path("/envs/salm"))


if __name__ == "__main__":
    unittest.main()
