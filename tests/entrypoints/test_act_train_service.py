"""ACT service configuration and checkpoint contract."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from act_train_service.cli import _checkpoints, _write_config, main
from act_train_service.validation import InputError, resolve


class ActTrainServiceTest(unittest.TestCase):
    def test_legacy_config_and_checkpoint_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "config.yaml"
            template = Path(__file__).resolve().parents[2] / "docker/act/act-legacy.yaml"
            _write_config(template, target, {"source_dataset_path": "/datasets/demo", "max_steps": 2,
                                           "resume_from": "/outputs/previous"}, root)
            config = yaml.safe_load(target.read_text())
            self.assertEqual(config["data"]["dataset_root"], "/datasets/demo")
            self.assertEqual(config["checkpoint"], "/outputs/previous")
            self.assertEqual(config["scheduler"]["total_steps"], 2)
            checkpoint_root = root / "artifacts/run/checkpoints"
            weights = checkpoint_root / "step_00000002" / "model.pt"
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"weights")
            self.assertEqual(_checkpoints(root), [weights])
            weights.write_bytes(b"")
            self.assertEqual(_checkpoints(root), [])

    def test_dry_run_emits_legacy_training_command(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "datasets/demo/meta").mkdir(parents=True)
            (root / "datasets/demo/meta/info.json").write_text("{}")
            repo = Path(__file__).resolve().parents[2]
            env = {"ACT_SERVICE_ROOT": str(repo), "NEXUS_JOB_ID": "test",
                   "NEXUS_OUTPUT_ROOT": str(root / "outputs")}
            out = io.StringIO()
            with patch.dict(os.environ, env), contextlib.redirect_stdout(out):
                result = main(["run-preset", "--preset", "act-bc", "--params-json",
                               json.dumps({"dataset_path": str(root / "datasets/demo"), "dry_run": True})])
            events = [json.loads(line) for line in out.getvalue().splitlines()]
            self.assertEqual(result, 0)
            self.assertEqual(events[-1]["status"], "success")
            resolved = next(e["resolved_commands"] for e in events if "resolved_commands" in e)
            self.assertEqual(resolved[0]["argv"][1:3], ["scripts/train.py", "--train_config"])
            self.assertEqual(resolved[0]["cwd"], str(repo / "dodotnexus"))
            self.assertNotIn("CUDA_VISIBLE_DEVICES", resolved[0]["env"])

    def test_dataset_path_must_be_absolute_and_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "nested data" / "dataset"
            (dataset / "meta").mkdir(parents=True)
            (dataset / "meta/info.json").write_text("{}")
            self.assertEqual(resolve(json.dumps({"dataset_path": str(dataset)}))["source_dataset_path"], str(dataset))
            for value in ("relative/dataset", "", "/nonexistent-dataset-for-act-test"):
                with self.subTest(value=value), self.assertRaises(InputError):
                    resolve(json.dumps({"dataset_path": value}))

            with self.assertRaises(InputError) as error:
                resolve(json.dumps({"dataset_path": str(dataset), "gpu_ids": [0]}))
            self.assertEqual(error.exception.code, "PARAM_NOT_OVERRIDABLE")


if __name__ == "__main__":
    unittest.main()
