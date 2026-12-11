"""Translate with the validation-selected Marian checkpoint."""

import argparse
import torch
from opencc import OpenCC
from transformers import MarianMTModel, MarianTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--checkpoint", default="runs/pretrained/best")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    tokenizer = MarianTokenizer.from_pretrained(a.checkpoint)
    model = MarianMTModel.from_pretrained(a.checkpoint).to(a.device).eval()
    from nmt.data import english

    inputs = tokenizer(">>cmn_Hans<< " + english(a.text), return_tensors="pt").to(
        a.device
    )
    with torch.inference_mode():
        result = model.generate(**inputs, num_beams=4, max_new_tokens=96)
    print(OpenCC("t2s").convert(tokenizer.decode(result[0], skip_special_tokens=True)))


if __name__ == "__main__":
    main()
