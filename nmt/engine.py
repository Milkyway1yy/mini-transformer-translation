"""Epoch-boundary checkpoints with optimizer and random-state restoration."""

import argparse, json, math, os, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
from .data import Corpus, sha
from .models import build


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def token_loss(logits, target, smoothing=0):
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        ignore_index=0,
        label_smoothing=smoothing,
        reduction="sum",
    )


def minibatches(items, batch_size, rng):
    order = list(range(len(items)))
    rng.shuffle(order)
    # Local length sorting reduces padding without imposing a global curriculum.
    for offset in range(0, len(order), batch_size * 30):
        bucket = sorted(
            order[offset : offset + batch_size * 30],
            key=lambda i: len(items[i][0]) + len(items[i][1]),
        )
        batches = [
            bucket[i : i + batch_size] for i in range(0, len(bucket), batch_size)
        ]
        rng.shuffle(batches)
        for indices in batches:
            yield [items[i] for i in indices]


def train(config, data, out, seed=42, device="cpu", resume=False, epochs_override=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    config = (
        json.loads(Path(config).read_text()) if not isinstance(config, dict) else config
    )
    if epochs_override is not None:
        config = dict(config, epochs=epochs_override)
    corpus = Corpus(data)
    train_items = corpus.encode(corpus.rows("train"))
    val_items = corpus.encode(corpus.rows("val"))
    model = build(config["model"], len(corpus.src), len(corpus.tgt)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], betas=(0.9, 0.98), weight_decay=0.01
    )
    state_file = out / "last.pt"
    history = []
    best = float("inf")
    step = 0
    start_epoch = 1
    elapsed = 0
    source_hashes = {
        str(f.relative_to(Path(__file__).parent)): sha(f)
        for f in sorted(Path(__file__).parent.glob("*.py"))
    }
    if state_file.exists():
        if not resume:
            raise FileExistsError("Existing run; pass --resume or use another --out")
        state = torch.load(state_file, map_location=device, weights_only=False)
        if (
            state["config"] != config
            or state["manifest"] != corpus.manifest
            or state["seed"] != seed
        ):
            raise ValueError("Resume configuration/data mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"].cpu())
        random.setstate(state["random_rng"])
        history = state["history"]
        best = state["best"]
        step = state["step"]
        start_epoch = state["epoch"] + 1
        elapsed = history[-1]["seconds"]
    (out / "config.json").write_text(
        json.dumps(
            {
                "config": config,
                "seed": seed,
                "device": device,
                "parameters": sum(p.numel() for p in model.parameters()),
                "torch": torch.__version__,
                "source_sha256": source_hashes,
                "manifest": corpus.manifest,
            },
            indent=2,
        )
    )
    start = time.perf_counter()
    for epoch in range(start_epoch, config["epochs"] + 1):
        model.train()
        total = tokens = 0
        for items in minibatches(train_items, config["batch_size"], random):
            src, tgt = corpus.batch(items, device)
            step += 1
            rate = config["lr"] * min(
                step / config["warmup"], math.sqrt(config["warmup"] / step)
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            n = int(tgt[:, 1:].ne(0).sum())
            loss = (
                token_loss(
                    model(src, tgt[:, :-1]), tgt[:, 1:], config["label_smoothing"]
                )
                / n
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * n
            tokens += n
        model.eval()
        vl = vn = 0
        with torch.no_grad():
            for i in range(0, len(val_items), config["batch_size"]):
                src, tgt = corpus.batch(val_items[i : i + config["batch_size"]], device)
                vl += token_loss(model(src, tgt[:, :-1]), tgt[:, 1:]).item()
                vn += int(tgt[:, 1:].ne(0).sum())
        row = {
            "epoch": epoch,
            "step": step,
            "train_smoothed_nll": total / tokens,
            "validation_nll": vl / vn,
            "lr": rate,
            "seconds": elapsed + time.perf_counter() - start,
        }
        history.append(row)
        improved = row["validation_nll"] < best
        best = min(best, row["validation_nll"])
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "manifest": corpus.manifest,
            "seed": seed,
            "epoch": epoch,
            "step": step,
            "best": best,
            "history": history,
            "torch_rng": torch.get_rng_state(),
            "random_rng": random.getstate(),
        }
        if improved:
            atomic_save(state, out / "best.pt")
        atomic_save(state, state_file)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(row), flush=True)
    return history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", default="data/cmn")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int)
    a = p.parse_args()
    train(a.config, a.data, a.out, a.seed, a.device, a.resume, a.epochs)
