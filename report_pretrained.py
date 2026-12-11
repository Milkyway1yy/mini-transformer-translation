"""Summarize the completed pretrained comparison without selecting on test scores."""

import json
from pathlib import Path


def main():
    root = Path("runs/pretrained")
    base = json.loads((root / "baseline.json").read_text())
    tuned = json.loads((root / "selected.json").read_text())
    history = json.loads((root / "history.json").read_text())
    selected = min(history, key=lambda x: x["validation_nll"])
    assert len(base["predictions"]) == len(tuned["predictions"]) == 1500
    assert len(history) == 4
    assert all(__import__("math").isfinite(r["validation_nll"]) for r in history)
    lines = [
        "# Marian 预训练微调对照",
        "",
        "同一训练/验证/测试划分；种子42，3轮全参数微调，按验证token NLL选择检查点。两组均用beam 4。",
        "",
        "| 模型 | BLEU | chrF |",
        "|---|---:|---:|",
    ]
    for name, r in [("原始预训练模型", base), ("验证集选择模型", tuned)]:
        lines.append(
            f"| {name} | {r['metrics']['bleu']:.2f} | {r['metrics']['chrf']:.2f} |"
        )
    lines += [
        "",
        f"选中轮次：{selected['epoch']}（0代表未微调模型）。",
        f"BLEU变化：{tuned['metrics']['bleu']-base['metrics']['bleu']:+.2f}；chrF变化：{tuned['metrics']['chrf']-base['metrics']['chrf']:+.2f}。",
        "",
        "| 轮次 | 验证token NLL |",
        "|---|---:|",
    ]
    for r in history:
        lines.append(f"| {r['epoch']} | {r['validation_nll']:.4f} |")
    lines += [
        "",
        "本轮仅一个随机种子，不报告种子间标准差。预训练数据可能与Tatoeba重叠，不能将指标解释为完全未见数据上的泛化能力。与从零训练实验相比，预训练语料、模型规模、分词与解码均发生变化，分数差异不能归因于单一因素。",
        "",
        f"BLEU签名：`{base['metrics']['bleu_signature']}`",
        f"chrF签名：`{base['metrics']['chrf_signature']}`",
    ]
    Path("reports/PRETRAINED_RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
