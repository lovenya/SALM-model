"""Check CLI choices and checkpoint compatibility without importing model libraries."""

import argparse
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from salm.inference_options import (
    resolve_selection,
    validate_checkpoint_direction,
    validate_planner_selection,
)


class SelectionTests(unittest.TestCase):
    def test_direction_selects_trained_model(self):
        for direction in ("s2a", "a2s"):
            self.assertEqual(
                resolve_selection(None, direction, None, "none"),
                (direction, direction, "none"),
            )

    def test_existing_a2s_mode_selects_a2s_manifest(self):
        self.assertEqual(resolve_selection("a2s", None, None, "none"), ("a2s", "a2s", "none"))

    def test_control_modes_keep_default_and_explicit_directions(self):
        for mode in ("rung0", "rung1", "b0"):
            self.assertEqual(resolve_selection(mode, None, None, "none"), (mode, "s2a", "none"))
            self.assertEqual(resolve_selection(mode, "a2s", None, "none"), (mode, "a2s", "none"))

    def test_model_selects_acoustic_planner_path(self):
        for model in ("flat", "hierarchical"):
            self.assertEqual(
                resolve_selection(None, "a2s", model, "none"),
                ("a2s", "a2s", "codebook_lm"),
            )

    def test_conflicting_choices_fail(self):
        for choices in (
            ("a2s", "s2a", None, "none"),
            (None, "s2a", "flat", "none"),
            ("rung0", "a2s", "flat", "none"),
            (None, "a2s", "flat", "oracle"),
            (None, None, None, "none"),
        ):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                resolve_selection(*choices)


class CheckpointTests(unittest.TestCase):
    def test_saved_directions_and_legacy_architectures(self):
        for direction in ("a2s", "s2a"):
            validate_checkpoint_direction({"direction": direction}, direction)
            validate_checkpoint_direction({"arch": direction + "_audioldm_encoder_xformer"}, direction)
        validate_checkpoint_direction({}, "s2a")

    def test_direction_mismatch_and_inconsistent_metadata_fail(self):
        for config, requested in (
            ({"direction": "a2s"}, "s2a"),
            ({"arch": "s2a_audioldm_whisper_xformer"}, "a2s"),
            ({"direction": "s2a", "arch": "a2s_audioldm_clapseq_xformer"}, "s2a"),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_checkpoint_direction(config, requested)

    def test_planner_inference_and_matching_selection(self):
        for payload, expected in (
            ({"dedup": True, "hier": True}, "hierarchical"),
            ({"dedup": True}, "flat"),
            ({}, "frame-level"),
        ):
            self.assertEqual(validate_planner_selection(payload, None), expected)
            if expected != "frame-level":
                self.assertEqual(validate_planner_selection(payload, expected), expected)

    def test_requested_model_cannot_override_checkpoint_type(self):
        for payload, model in (
            ({"dedup": True, "hier": True}, "flat"),
            ({"dedup": True}, "hierarchical"),
            ({}, "flat"),
            ({"hier": True}, None),
        ):
            with self.subTest(payload=payload, model=model), self.assertRaises(ValueError):
                validate_planner_selection(payload, model)


class ParserIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Execute the real parser and preflight through its first filesystem operation.
        # No model imports, checkpoint loads, directory writes or network access are needed.
        tree = ast.parse((ROOT / "src/salm/generate.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        stop = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "out_dir" for t in n.targets))
        main.body = main.body[:stop] + [ast.Return(value=ast.Call(
            func=ast.Name(id="vars", ctx=ast.Load()),
            args=[ast.Name(id="args", ctx=ast.Load())], keywords=[],
        ))]
        module = ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[]))
        namespace = {
            "argparse": argparse,
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
            "resolve_selection": resolve_selection,
            "log": lambda message: None,
        }
        exec(compile(module, "generate_parser", "exec"), namespace)
        cls.parse = staticmethod(namespace["main"])

    def run_parser(self, *args):
        with patch.object(sys, "argv", ["generate", *args, "--out-dir", "unused"]):
            return self.parse()

    def test_a2s_public_interface_sets_model_and_source(self):
        parsed = self.run_parser(
            "--direction", "a2s", "--model", "hierarchical", "--checkpoint", "renderer.pt",
            "--content-lm-checkpoint", "planner.pt", "--ctc-checkpoint", "ctc.pt",
        )
        self.assertEqual((parsed["mode"], parsed["direction"], parsed["content_source"]),
                         ("a2s", "a2s", "codebook_lm"))

    def test_s2a_public_interface(self):
        parsed = self.run_parser("--direction", "s2a", "--checkpoint", "s2a.pt")
        self.assertEqual((parsed["mode"], parsed["direction"]), ("s2a", "s2a"))

    def test_existing_control_interface(self):
        parsed = self.run_parser("--mode", "rung0", "--direction", "a2s")
        self.assertEqual((parsed["mode"], parsed["direction"]), ("rung0", "a2s"))

    def test_missing_planner_checkpoint_fails_before_filesystem_work(self):
        with self.assertRaises(SystemExit) as error:
            self.run_parser("--direction", "a2s", "--model", "flat", "--checkpoint", "r.pt",
                            "--ctc-checkpoint", "ctc.pt")
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
