"""Exercise the training script's checkpoint lifecycle with a tiny CPU model."""

import io
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch


class CPUModel(torch.nn.Linear):
    def cuda(self, device=None):
        return self


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
        self.root = Path(temp.name)
        self.events = []

    def load(self, name="cur"):
        return torch.load(self.root / f"model_{name}.pt", map_location="cpu", weights_only=True)

    def run_training(self, epochs, scores, resume=False, batch_size=1):
        scores = iter(scores)
        argv = ["train.py", "--epochs", str(epochs), "--batch_size", str(batch_size), "--save_dir", str(self.root)]
        if resume:
            argv.append("--resume_training")

        def train(epoch, model, optimizer, loss_fn, loader, *_):
            self.assertEqual(len(loader), 1)
            self.events.append(epoch)
            optimizer.zero_grad()
            model(torch.ones(1, 1)).sum().backward()
            optimizer.step()
            return float(epoch + 1)

        def evaluate(*_):
            self.events.append("eval")
            score = next(scores)
            return score, score, score, [0], [], [], [], []

        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                patch("dataset.Badminton_Dataset", return_value=[0]), \
                patch.multiple("utils", get_model=lambda *_: CPUModel(1, 1),
                               model_summary=lambda *_: None, plot_result=lambda *_: None,
                               train=train, evaluation=evaluate):
            runpy.run_path(str(Path(__file__).resolve().parents[1] / "train.py"), run_name="__main__")

    def test_train_when_batch_is_larger_than_dataset(self):
        self.run_training(1, [0.7], batch_size=10)
        self.assertEqual(self.events, [0, "eval"])

    def test_resume_after_first_epoch_preserves_best(self):
        self.run_training(1, [0.8])
        first = self.load()
        self.assertEqual(first["epoch"], 0)
        self.assertEqual(first["test_acc"]["accuracy"], [0.8])
        self.run_training(2, [0.2], resume=True)
        self.assertEqual(self.events, [0, "eval", 1, "eval"])
        for name in ("cur", "last"):
            state = self.load(name)
            self.assertEqual(state["epoch"], 1)
            self.assertEqual(state["loss_list"], [1.0, 2.0])
            self.assertEqual(state["test_acc"]["accuracy"], [0.8, 0.2])
            self.assertTrue(all(len(values) == 2 for values in state["test_acc"].values()))
            self.assertEqual(state["optimizer_state_dict"]["state"][0]["step"].item(), 2)
        self.assertEqual(self.load("best")["epoch"], 0)

    def test_legacy_empty_history_is_recovered_before_training(self):
        self.run_training(1, [0.7])
        legacy = self.load()
        for values in legacy["test_acc"].values():
            values.clear()
        torch.save(legacy, self.root / "model_cur.pt")
        self.events.clear()
        self.run_training(2, [0.7, 0.9], resume=True)
        self.assertEqual(self.events, ["eval", 1, "eval"])
        self.assertEqual(self.load()["test_acc"]["accuracy"], [0.7, 0.9])
        self.assertEqual(self.load("best")["epoch"], 1)

    def test_resuming_with_completed_epoch_count_fails_early(self):
        self.run_training(1, [0.5])
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            self.run_training(1, [], resume=True)
        self.assertIn("--epochs", errors.getvalue())
        self.assertEqual(self.events, [0, "eval"])


if __name__ == "__main__":
    unittest.main()
