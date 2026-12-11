"""Marian fine-tuning; validation selects checkpoints before test evaluation."""

import argparse, hashlib, json, random, time
from pathlib import Path
import torch
from transformers import MarianMTModel, MarianTokenizer
from opencc import OpenCC
from nmt.evaluate import scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Helsinki-NLP/opus-mt-en-zh")
    p.add_argument("--revision", required=True, help="Immutable Hugging Face commit")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default="runs/pretrained")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise RuntimeError("Use a new output directory to preserve previous results")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    tokenizer = MarianTokenizer.from_pretrained(a.model, revision=a.revision)
    model = MarianMTModel.from_pretrained(a.model, revision=a.revision).to(a.device)
    prefix = ">>cmn_Hans<< "
    if ">>cmn_Hans<<" not in tokenizer.get_vocab():
        raise ValueError("Missing Chinese language token")
    data = {
        s: json.loads(Path(f"data/cmn/{s}.json").read_text())
        for s in ["train", "val", "test"]
    }

    def batch(rows):
        return tokenizer(
            [prefix + r["source"] for r in rows],
            text_target=[r["target"] for r in rows],
            padding=True,
            return_tensors="pt",
        )

    def loss_batch(rows):
        b = batch(rows)
        b["labels"][b["labels"] == tokenizer.pad_token_id] = -100
        return b.to(a.device)

    @torch.no_grad()
    def validate():
        model.eval()
        total = count = 0
        for i in range(0, len(data["val"]), a.batch_size):
            b = loss_batch(data["val"][i : i + a.batch_size])
            n = (b["labels"] != -100).sum().item()
            total += model(**b).loss.item() * n
            count += n
        return total / count

    @torch.no_grad()
    def evaluate():
        model.eval()
        pred = []
        convert = OpenCC("t2s")
        for i in range(0, len(data["test"]), a.batch_size):
            rows = data["test"][i : i + a.batch_size]
            b = tokenizer(
                [prefix + r["source"] for r in rows], padding=True, return_tensors="pt"
            )
            b = b.to(a.device)
            ids = model.generate(**b, num_beams=4, max_new_tokens=96)
            pred.extend(
                convert.convert(x)
                for x in tokenizer.batch_decode(ids, skip_special_tokens=True)
            )
        return {
            "metrics": scores(pred, [r["target"] for r in data["test"]]),
            "predictions": pred,
        }

    out.mkdir(parents=True)
    protocol = vars(a) | {
        "seed": 42,
        "lr": 2e-5,
        "prefix": prefix,
        "beam": 4,
        "max_new_tokens": 96,
        "data_sha256": {
            s: hashlib.sha256(Path(f"data/cmn/{s}.json").read_bytes()).hexdigest()
            for s in data
        },
        "caveat": "Pretraining overlap with Tatoeba cannot be ruled out; this is not an unseen-data benchmark.",
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    best = validate()
    history = [{"epoch": 0, "validation_nll": best}]
    model.save_pretrained(out / "best")
    tokenizer.save_pretrained(out / "best")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    start = time.monotonic()
    for epoch in range(1, a.epochs + 1):
        model.train()
        rows = list(data["train"])
        random.shuffle(rows)
        for i in range(0, len(rows), a.batch_size):
            optimizer.zero_grad()
            loss = model(**loss_batch(rows[i : i + a.batch_size])).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if i % (a.batch_size * 100) == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "examples": i + a.batch_size,
                            "loss": loss.item(),
                            "seconds": time.monotonic() - start,
                        }
                    ),
                    flush=True,
                )
        val = validate()
        history.append({"epoch": epoch, "validation_nll": val})
        print(history[-1], flush=True)
        if val < best:
            best = val
            model.save_pretrained(out / "best")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "history": history,
                "protocol": protocol,
            },
            out / "last.pt",
        )
    model = MarianMTModel.from_pretrained(a.model, revision=a.revision).to(a.device)
    (out / "baseline.json").write_text(
        json.dumps(evaluate(), ensure_ascii=False, indent=2)
    )
    model = MarianMTModel.from_pretrained(out / "best").to(a.device)
    (out / "selected.json").write_text(
        json.dumps(evaluate(), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
