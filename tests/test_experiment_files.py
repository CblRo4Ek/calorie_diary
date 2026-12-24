import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn
import random
import numpy as np

from scripts.experiment_files import (
    artifact_valid, atomic_write, begin_run, finish_run, run_complete, save_artifact,
)
from scripts.simple_baseline import experiment_inputs, extract_features, evaluate_food_yolo


class FileChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "data.yaml").write_text("names: [food]\n")
        for split in ("train", "val", "test"):
            image = self.root / "images" / split / "image.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"first image")
            label = self.root / "labels" / split / "image.txt"
            label.parent.mkdir(parents=True)
            label.write_text("0 0.5 0.5 0.4 0.4\n")
            (self.root / f"{split}.txt").write_text(f"images/{split}/image.jpg\n")
        for name in ("coco.pt", "food.pt"):
            (self.root / name).write_bytes(b"weights")
        self.args = SimpleNamespace(coco_weights=self.root / "coco.pt", food_weights=self.root / "food.pt",
            image_size=64, proposal_conf=0.01, nms_iou=0.7, max_proposals=5,
            background_per_image=1, eval_conf=0.001, max_detections=300, device="cpu")

    def context(self):
        return experiment_inputs(self.root, self.args)[2]["id"]

    def test_image_changes_invalidate_context_even_when_size_is_unchanged(self):
        before = self.context()
        (self.root / "images/train/image.jpg").write_bytes(b"other image")
        self.assertNotEqual(before, self.context())

    def test_labels_and_split_lists_invalidate_context(self):
        before = self.context()
        (self.root / "labels/test/image.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        changed = self.context()
        self.assertNotEqual(before, changed)
        (self.root / "test.txt").write_text("./images/test/image.jpg\n")
        self.assertNotEqual(changed, self.context())

    def test_both_weight_files_and_evaluation_settings_invalidate_context(self):
        for name in ("coco.pt", "food.pt"):
            before = self.context()
            (self.root / name).write_bytes(b"changed weights")
            self.assertNotEqual(before, self.context())
        before = self.context()
        self.args.eval_conf = 0.02
        self.assertNotEqual(before, self.context())

    def test_missing_metadata_wrong_context_and_corruption_are_rejected(self):
        path = self.root / "metrics.json"
        path.write_text("{}")
        self.assertFalse(artifact_valid(path, "a"))
        save_artifact(path, "a", lambda p: p.write_text("{}"))
        self.assertTrue(artifact_valid(path, "a"))
        self.assertFalse(artifact_valid(path, "b"))
        path.write_text('{"changed": true}')
        self.assertFalse(artifact_valid(path, "a"))

    def test_atomic_write_keeps_previous_file_after_interruption(self):
        path = self.root / "best.pt"
        path.write_bytes(b"complete checkpoint")
        def interrupted(temporary):
            temporary.write_bytes(b"partial checkpoint")
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            atomic_write(path, interrupted)
        self.assertEqual(path.read_bytes(), b"complete checkpoint")
        self.assertEqual(list(self.root.glob("best.pt.*.tmp")), [])

    def test_incomplete_history_cannot_be_marked_complete(self):
        context = {"epochs": 2}
        begin_run(self.root, context)
        (self.root / "best.pt").write_bytes(b"best checkpoint")
        (self.root / "history.csv").write_text("epoch,train_loss\n1,0.5\n")
        with self.assertRaisesRegex(ValueError, "последнюю эпоху"):
            finish_run(self.root, context)
        self.assertFalse(run_complete(self.root, context))

    def test_unverified_features_and_metrics_are_recomputed(self):
        output = self.root / "output"
        output.mkdir()
        save_artifact(output / "features.pt", "old", lambda p: torch.save({"stale": True}, p))
        save_artifact(output / "yolo_metrics.json", "old", lambda p: p.write_text("{}"))
        with patch("scripts.simple_baseline.frozen_model", side_effect=RuntimeError("recompute")):
            with self.assertRaisesRegex(RuntimeError, "recompute"):
                extract_features({}, ["food"], self.args, output, "new")
            with self.assertRaisesRegex(RuntimeError, "recompute"):
                evaluate_food_yolo({}, ["food"], self.args, output, "new")


class TrainingRestartChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/05_simple_baseline_comparison.ipynb").read_text())
        cls.training_code = next("".join(c["source"]) for c in notebook["cells"]
                                 if c["cell_type"] == "code" and "".join(c["source"]).startswith("for seed in seeds:"))

    def scope(self, directory):
        return dict(random=random, np=np, torch=torch, nn=nn, pd=pd, seeds=[42],
            epochs=2, batch_size=4, learning_rate=0.001, weight_decay=0.0001,
            device="cpu", names=["food"], model_dir=directory,
            context="verified-data", training_source_hash="test-source",
            args=SimpleNamespace(validate_every=1), models={}, checkpoints={}, run_contexts={},
            X_train=torch.arange(32, dtype=torch.float32).reshape(8, 4) / 32,
            y_train=torch.tensor([0, 1] * 4), mean_device=torch.zeros(4), std_device=torch.ones(4),
            train_mean=torch.zeros(4), train_std=torch.ones(4), cache={"val": {}},
            loss_fn=nn.CrossEntropyLoss(), evaluate_linear=lambda *a: ({"mAP50-95": 0.5}, None),
            atomic_write=atomic_write, begin_run=begin_run, finish_run=finish_run, run_complete=run_complete)

    def execute(self, scope):
        exec(compile(self.training_code, "<actual notebook training cell>", "exec"), scope)

    def test_restart_after_best_checkpoint_before_history(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            scope = self.scope(root / "interrupted")
            def interrupted(path, writer):
                if Path(path).name == "history.csv":
                    raise KeyboardInterrupt()
                atomic_write(path, writer)
            scope["atomic_write"] = interrupted
            with self.assertRaises(KeyboardInterrupt):
                self.execute(scope)
            seed_dir = scope["model_dir"] / "linear_seed_42"
            self.assertTrue((seed_dir / "best.pt").exists())
            self.assertFalse((seed_dir / "history.csv").exists())
            self.assertFalse(run_complete(seed_dir, scope["run_contexts"][42]))
            scope["atomic_write"] = atomic_write
            self.execute(scope)
            self.assertTrue(run_complete(seed_dir, scope["run_contexts"][42]))
            history = pd.read_csv(seed_dir / "history.csv")
            self.assertEqual(history["epoch"].tolist(), [1, 2])
            self.assertEqual(scope["checkpoints"][42]["epoch"], 1)
            reference = self.scope(root / "uninterrupted")
            self.execute(reference)
            for name, value in scope["models"][42].state_dict().items():
                torch.testing.assert_close(value, reference["models"][42].state_dict()[name])

    def test_restart_when_finish_marker_was_not_written(self):
        with TemporaryDirectory() as temporary:
            scope = self.scope(Path(temporary))
            scope["finish_run"] = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())
            with self.assertRaises(KeyboardInterrupt):
                self.execute(scope)
            seed_dir = Path(temporary) / "linear_seed_42"
            self.assertTrue((seed_dir / "history.csv").exists())
            self.assertFalse(run_complete(seed_dir, scope["run_contexts"][42]))
            scope["finish_run"] = finish_run
            self.execute(scope)
            self.assertTrue(run_complete(seed_dir, scope["run_contexts"][42]))

    def test_complete_run_is_reused_but_corrupted_history_is_not(self):
        with TemporaryDirectory() as temporary:
            scope = self.scope(Path(temporary))
            self.execute(scope)
            scope["evaluate_linear"] = lambda *a: self.fail("Completed run was retrained")
            self.execute(scope)
            seed_dir = Path(temporary) / "linear_seed_42"
            run_context = scope["run_contexts"][42]
            self.assertFalse(run_complete(seed_dir, {**run_context, "epochs": 3}))
            (seed_dir / "history.csv").write_text("epoch,train_loss\n1,0\n")
            self.assertFalse(run_complete(seed_dir, run_context))


if __name__ == "__main__":
    unittest.main()
