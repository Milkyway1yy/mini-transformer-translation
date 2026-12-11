"""Corpus preparation and train-only SentencePiece tokenization."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
import zipfile
from pathlib import Path
import sentencepiece as spm
import torch
from opencc import OpenCC

PAD, UNK, BOS, EOS = 0, 1, 2, 3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def english(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]", text))


def group_key(text):
    # Punctuation and numeric variants stay in the same split.
    return " ".join(
        re.findall(r"[a-z]+(?:'[a-z]+)?|<num>", re.sub(r"\d+", "<num>", english(text)))
    )


def prepare(archive, previous, out, seed=17291):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out}: choose a fresh data directory")
    cc = OpenCC("t2s")
    groups = {}
    counts = {"raw": 0, "filtered": 0, "duplicate_pairs": 0}
    seen = set()
    with zipfile.ZipFile(archive) as z:
        lines = z.read("cmn.txt").decode("utf-8").splitlines()
        license_text = z.read("_about.txt").decode("utf-8")
    for line in lines:
        counts["raw"] += 1
        parts = line.split("\t")
        if len(parts) != 3:
            counts["filtered"] += 1
            continue
        src = english(parts[0])
        tgt = cc.convert(unicodedata.normalize("NFKC", parts[1])).strip()
        if not (
            2 <= len(src.split()) <= 24
            and 2 <= len(tgt) <= 48
            and re.search("[\u4e00-\u9fff]", tgt)
        ):
            counts["filtered"] += 1
            continue
        key = group_key(src)
        if not key:
            continue
        if (src, tgt) in seen:
            counts["duplicate_pairs"] += 1
            continue
        seen.add((src, tgt))
        groups.setdefault(key, []).append(
            {"source": src, "target": tgt, "attribution": parts[2]}
        )
    exposed = set()
    for f in Path(previous).glob("*.json"):
        if f.stem not in ["train", "val", "test"]:
            continue
        for r in json.loads(f.read_text()):
            exposed.add(group_key(r[0]))
    rng = random.Random(seed)
    fresh = sorted(set(groups) - exposed)
    rng.shuffle(fresh)
    if len(fresh) < 2000:
        raise ValueError("Insufficient unexposed groups for the locked test split")
    test = set(fresh[:1500])
    remaining = sorted(set(groups) - test)
    rng.shuffle(remaining)
    val = set(remaining[:1500])
    train = set(remaining[1500:])
    splits = {"train": train, "val": val, "test": test}
    out.mkdir(parents=True)
    for name, keys in splits.items():
        # One deterministic source/reference per group avoids oversampling paraphrases.
        rows = [
            sorted(groups[k], key=lambda r: (r["source"], r["target"]))[0]
            | {"group": k}
            for k in sorted(keys)
        ]
        (out / f"{name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2)
        )
    counts.update({k: len(v) for k, v in splits.items()})
    manifest = {
        "archive_sha256": sha(archive),
        "source": "https://www.manythings.org/anki/cmn-eng.zip",
        "seed": seed,
        "counts": counts,
        "previous_exposed_groups": len(exposed),
        "new_test_exposed_overlap": len(test & exposed),
        "normalization": "NFKC; English lowercase; OpenCC t2s; punctuation/numeric variants grouped",
        "split_sha256": {n: sha(out / f"{n}.json") for n in splits},
        "limits": "No semantic or scene-level deduplication; one reference per group.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "DATA_LICENSE.txt").write_text(license_text)
    rows = json.loads((out / "train.json").read_text())
    for lang, field in [("src", "source"), ("tgt", "target")]:
        text = out / f"{lang}.txt"
        text.write_text("\n".join(r[field] for r in rows))
        spm.SentencePieceTrainer.train(
            input=str(text),
            model_prefix=str(out / lang),
            model_type="bpe",
            vocab_size=4000,
            character_coverage=1.0,
            pad_id=PAD,
            unk_id=UNK,
            bos_id=BOS,
            eos_id=EOS,
            shuffle_input_sentence=False,
            num_threads=1,
            hard_vocab_limit=False,
            minloglevel=2,
        )
        text.unlink()
    manifest["tokenizer_sha256"] = {x: sha(out / f"{x}.model") for x in ["src", "tgt"]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


class Corpus:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.src = spm.SentencePieceProcessor(model_file=str(self.path / "src.model"))
        self.tgt = spm.SentencePieceProcessor(model_file=str(self.path / "tgt.model"))
        for lang in ["src", "tgt"]:
            assert (
                sha(self.path / f"{lang}.model")
                == self.manifest["tokenizer_sha256"][lang]
            )

    def rows(self, split):
        path = self.path / f"{split}.json"
        if sha(path) != self.manifest["split_sha256"][split]:
            raise ValueError("Split hash mismatch")
        return json.loads(path.read_text())

    def encode(self, rows):
        return [
            (
                self.src.encode(r["source"]) + [EOS],
                [BOS] + self.tgt.encode(r["target"]) + [EOS],
            )
            for r in rows
        ]

    def batch(self, items, device="cpu"):
        def pad(values):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(v) for v in values], batch_first=True, padding_value=PAD
            ).to(device)

        return pad([x[0] for x in items]), pad([x[1] for x in items])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--previous", required=True)
    p.add_argument("--out", default="data/cmn")
    a = p.parse_args()
    prepare(a.archive, a.previous, a.out)
