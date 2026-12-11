import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import torch
from nmt import engine


class FakeCorpus:
    def __init__(self, path):
        self.manifest = {"test_fixture": True}
        self.src = range(12)
        self.tgt = range(12)

    def rows(self, split):
        return [([4, 5, 3], [2, 8, 9, 3]), ([6, 7, 3], [2, 10, 11, 3])] * 2

    def encode(self, rows):
        return rows

    def batch(self, rows, device):
        return torch.tensor([x for x, y in rows]).to(device), torch.tensor(
            [y for x, y in rows]
        ).to(device)


class ResumeTests(unittest.TestCase):
    def test_epoch_boundary_resume_matches_uninterrupted(self):
        cfg = {
            "model": {
                "architecture": "transformer",
                "d": 32,
                "layers": 1,
                "heads": 4,
                "dropout": 0.1,
            },
            "batch_size": 2,
            "epochs": 2,
            "lr": 0.001,
            "warmup": 2,
            "label_smoothing": 0.1,
        }
        with tempfile.TemporaryDirectory() as d, patch.object(
            engine, "Corpus", FakeCorpus
        ):
            a = Path(d) / "a"
            b = Path(d) / "b"
            engine.train(cfg, "unused", a)
            save = engine.atomic_save

            def interrupt(state, path):
                save(state, path)
                if Path(path).name == "last.pt" and state["epoch"] == 1:
                    raise InterruptedError

            with patch.object(engine, "atomic_save", interrupt):
                with self.assertRaises(InterruptedError):
                    engine.train(cfg, "unused", b)
            engine.train(cfg, "unused", b, resume=True)
            x = torch.load(a / "last.pt", weights_only=False)
            y = torch.load(b / "last.pt", weights_only=False)
            for key in x["model"]:
                torch.testing.assert_close(
                    x["model"][key], y["model"][key], atol=0, rtol=0
                )
