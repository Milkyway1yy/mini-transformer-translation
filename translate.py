import argparse
import torch
from nmt.data import Corpus, english
from nmt.models import build, generate
from nmt.evaluate import decode

p = argparse.ArgumentParser()
p.add_argument("text")
p.add_argument("--checkpoint", required=True)
p.add_argument("--data", default="data/cmn")
a = p.parse_args()
c = Corpus(a.data)
state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
if state["manifest"] != c.manifest:
    raise ValueError("Tokenizer/data differs from checkpoint")
m = build(state["config"]["model"], len(c.src), len(c.tgt))
m.load_state_dict(state["model"])
s = torch.tensor([c.src.encode(english(a.text)) + [3]])
print(decode(c.tgt, generate(m, s)[0]))
