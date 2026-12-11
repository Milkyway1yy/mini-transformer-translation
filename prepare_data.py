"""Rebuild the locked corpus from the original archive and exposure hashes."""

import argparse, hashlib, json, random, re, unicodedata, zipfile
from pathlib import Path
import sentencepiece as spm
from opencc import OpenCC
from nmt.data import english, group_key, sha, PAD, UNK, BOS, EOS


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
    previous_path = Path(previous)
    parts = sorted(previous_path.glob("*.sha256")) if previous_path.is_dir() else [previous_path]
    exposed_hashes = {line for part in parts for line in part.read_text().splitlines()}
    exposed = {
        k for k in groups if hashlib.sha256(k.encode()).hexdigest() in exposed_hashes
    }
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
        "previous_exposed_groups": len(exposed_hashes),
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--previous", default="previous-groups")
    p.add_argument("--out", default="data/cmn")
    a = p.parse_args()
    expected = "d606361aa7312dcdfb15ef4fc51cb1e7ed8bc2dc608a7b192626cd36e8403106"
    if sha(a.archive) != expected:
        raise ValueError("Archive differs from the locked experiment version")
    prepare(a.archive, a.previous, a.out)
