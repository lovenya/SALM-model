"""Check evaluator modality/provenance and immutable chunk consolidation without models."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORT = load_tool("generation_export", "scripts/export_eval_manifest.py")
FINALIZE = load_tool("chunk_finalize", "scripts/a2s/finalize_chunked_generation.py")


def invoke(tool, *arguments):
    output = io.StringIO()
    with patch.object(sys, "argv", ["tool", *map(str, arguments)]), redirect_stdout(output):
        result = tool.main()
    return result, output.getvalue()


class GenerationExportTests(unittest.TestCase):
    def test_direction_preserves_reference_modality_and_prompt_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "generation"
            (source / "audio").mkdir(parents=True)
            generated = source / "audio/example.wav"
            generated.write_bytes(b"unchanged media payload")
            for stage, mode, expected_audio, expected_prompt in (
                ("a2s", "a2s", "ambient.wav", None),
                ("s2a", "s2a", "target.wav", None),
                ("t2a", "rung0", "target.wav", "rain outside"),
            ):
                with self.subTest(stage=stage):
                    row = {
                        "sample_id": "example", "status": "success",
                        "generated_file": "/old/location/example.wav",
                        "generated_file_rel": "audio/example.wav",
                        "condition_file": "ambient.wav", "reference_audio_file": "target.wav",
                        "speech_file": "speech.wav", "speech_text": "bring an umbrella",
                        "audio_cap": "rain outside",
                    }
                    (source / "manifest.jsonl").write_text(json.dumps(row) + "\n")
                    (source / "summary.json").write_text(json.dumps({"mode": mode}))
                    out = root / stage
                    result, message = invoke(EXPORT, "--generation-dir", source,
                        "--out-dir", out, "--stage", stage)
                    self.assertEqual(result, 0)
                    exported = json.loads((out / "manifest.jsonl").read_text())
                    self.assertEqual(exported["input"]["audio_file"], expected_audio)
                    self.assertEqual(exported["input"]["speech_file"], "speech.wav")
                    self.assertEqual(exported["input"]["prompt"], expected_prompt)
                    self.assertEqual((out / exported["output"]["audio_file"]).read_bytes(),
                        generated.read_bytes())
                    self.assertIn(f'--direction {"a2s" if stage == "a2s" else "s2a"}', message)

    def test_export_reports_excluded_failed_generations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "manifest.jsonl").write_text(json.dumps({
                "sample_id": "failed", "status": "error"
            }) + "\n")
            invoke(EXPORT, "--generation-dir", source, "--out-dir", root / "out")
            meta = json.loads((root / "out/export_meta.json").read_text())
            self.assertEqual((meta["rows_in"], meta["rows_out"], meta["skipped"]), (1, 0, 1))

    def test_consolidation_survives_chunk_rename_and_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            chunk = root / "chunks/chunk_000"
            (chunk / "audio").mkdir(parents=True)
            media = chunk / "audio/example.wav"
            media.write_bytes(b"original payload")
            (chunk / "manifest.jsonl").write_text(json.dumps({
                "sample_id": "example", "status": "success",
                "generated_file": "/old/partial/audio/example.wav",
                "generated_file_rel": "audio/example.wav",
            }) + "\n")
            out = root / "final"
            args = ("--chunks-root", root / "chunks", "--out-dir", out, "--expected", 1)
            self.assertEqual(invoke(FINALIZE, *args)[0], 0)
            row = json.loads((out / "manifest.jsonl").read_text())
            self.assertEqual(Path(row["generated_file"]).read_bytes(), media.read_bytes())
            self.assertEqual((out / row["generated_file_rel"]).read_bytes(), media.read_bytes())
            with self.assertRaises(SystemExit):
                invoke(FINALIZE, *args)
            self.assertEqual(media.read_bytes(), b"original payload")


if __name__ == "__main__":
    unittest.main()
