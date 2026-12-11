"""Evaluate only after all selected checkpoints have been sealed."""

import argparse, collections, json, math, time
from pathlib import Path
import torch
from sacrebleu.metrics import BLEU, CHRF
from .data import Corpus, sha
from .models import build, generate


def scores(hypotheses, references):
    bleu = BLEU(tokenize="zh")
    chrf = CHRF()
    return {
        "bleu": bleu.corpus_score(hypotheses, [references]).score,
        "chrf": chrf.corpus_score(hypotheses, [references]).score,
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }


def decode(tokenizer, row):
    ids = row.tolist()
    if 3 in ids:
        ids = ids[: ids.index(3)]
    return tokenizer.decode(ids)


def retrieval(train, test, tokenizer):
    counts = [collections.Counter(tokenizer.encode(r["source"])) for r in train]
    df = collections.Counter(w for row in counts for w in row)
    idf = {w: math.log((1 + len(train)) / (1 + n)) + 1 for w, n in df.items()}
    index = collections.defaultdict(list)
    for i, row in enumerate(counts):
        weights = {w: (1 + math.log(n)) * idf[w] for w, n in row.items()}
        norm = math.sqrt(sum(v * v for v in weights.values()))
        for w, v in weights.items():
            index[w].append((i, v / norm))
    result = []
    for r in test:
        c = collections.Counter(tokenizer.encode(r["source"]))
        similarities = collections.defaultdict(float)
        for w, n in c.items():
            if w not in idf:
                continue
            q = (1 + math.log(n)) * idf[w]
            for i, value in index[w]:
                similarities[i] += q * value
        best = (
            max(similarities, key=lambda i: (similarities[i], -i))
            if similarities
            else 0
        )
        result.append(
            {
                "source": r["source"],
                "reference": r["target"],
                "prediction": train[best]["target"],
                "retrieved_source": train[best]["source"],
            }
        )
    return result


def evaluate_all(root, data):
    root = Path(root)
    seal = json.loads((root / "checkpoint-seal.json").read_text())
    plan = json.loads((root / "study-plan.json").read_text())
    if len(seal) != 9:
        raise ValueError("Nine frozen runs required")
    for p, digest in seal.items():
        if sha(root / p) != digest:
            raise ValueError("Checkpoint changed after sealing")
    corpus = Corpus(data)
    if sha(Path(data) / "manifest.json") != plan["data_manifest"]:
        raise ValueError("Data changed")
    test = corpus.rows("test")
    train = corpus.rows("train")
    out = root / "reports"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    baseline_path = out / "retrieval.json"
    if not baseline_path.exists():
        examples = retrieval(train, test, corpus.src)
        baseline = {
            "metrics": scores(
                [r["prediction"] for r in examples], [r["reference"] for r in examples]
            ),
            "examples": examples,
            "manifest_sha256": plan["data_manifest"],
        }
        baseline_path.write_text(json.dumps(baseline, ensure_ascii=False, indent=2))
    for path, digest in seal.items():
        checkpoint = root / path
        destination = checkpoint.parent / "test.json"
        if destination.exists():
            assert json.loads(destination.read_text())["checkpoint_sha256"] == digest
            continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert state["manifest"] == corpus.manifest
        model = build(state["config"]["model"], len(corpus.src), len(corpus.tgt))
        model.load_state_dict(state["model"])
        model.eval()
        items = corpus.encode(test)
        examples = []
        start = time.perf_counter()
        for i in range(0, len(items), 32):
            src, _ = corpus.batch(items[i : i + 32])
            generated = generate(model, src)
            for r, ids in zip(test[i : i + 32], generated):
                examples.append(
                    {
                        "source": r["source"],
                        "reference": r["target"],
                        "prediction": decode(corpus.tgt, ids),
                        "source_pieces": len(corpus.src.encode(r["source"])),
                        "hit_generation_limit": 3 not in ids.tolist(),
                    }
                )
        record = {
            "checkpoint_sha256": digest,
            "selected_epoch": state["epoch"],
            "seed": state["seed"],
            "test_sentences": len(test),
            "decoding": "greedy, max72 subword pieces",
            "seconds": time.perf_counter() - start,
            "metrics": scores(
                [x["prediction"] for x in examples], [x["reference"] for x in examples]
            ),
            "examples": examples,
        }
        destination.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(path, record["metrics"], flush=True)
    assert all(sha(root / p) == digest for p, digest in seal.items())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--data", default="data/cmn")
    a = p.parse_args()
    evaluate_all(a.root, a.data)
