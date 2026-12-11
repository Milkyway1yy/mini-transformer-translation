"""Rebuild tables and figures from sealed test outputs and training histories."""

import collections, json, statistics
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sacrebleu.metrics import CHRF
from nmt.evaluate import scores

ROOT = Path(__file__).resolve().parent
VARIANTS = ["gru", "transformer", "no-position"]
SEEDS = [42, 43, 44]


def main():
    records = {}
    metadata = {}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    for variant in VARIANTS:
        for seed in SEEDS:
            p = ROOT / "runs" / variant / f"seed-{seed}"
            records[variant, seed] = json.loads((p / "test.json").read_text())
            metadata[variant, seed] = json.loads((p / "config.json").read_text())
    baseline = json.loads((out / "retrieval.json").read_text())
    reference = [(x["source"], x["reference"]) for x in baseline["examples"]]
    for r in records.values():
        assert [(x["source"], x["reference"]) for x in r["examples"]] == reference
    summary = {}
    for variant in VARIANTS:
        summary[variant] = {}
        for metric in ["bleu", "chrf"]:
            values = [records[variant, s]["metrics"][metric] for s in SEEDS]
            summary[variant][metric] = {
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values),
                "values": values,
            }
        summary[variant]["parameters"] = metadata[variant, 42]["parameters"]
        summary[variant]["selected_epochs"] = [
            records[variant, s]["selected_epoch"] for s in SEEDS
        ]
        # Timings accumulate across epoch-boundary resumes; paused time is excluded.
        summary[variant]["training_seconds"] = [
            json.loads(
                (ROOT / "runs" / variant / f"seed-{seed}" / "history.json").read_text()
            )[-1]["seconds"]
            for seed in SEEDS
        ]
        summary[variant]["generation_limits"] = [
            sum(x["hit_generation_limit"] for x in records[variant, seed]["examples"])
            for seed in SEEDS
        ]
        # Character trigrams repeated at least three times: a diagnostic, not a quality metric.
        summary[variant]["repeated_trigrams"] = [
            sum(
                any(
                    n >= 3
                    for n in collections.Counter(
                        x["prediction"][i : i + 3]
                        for i in range(max(0, len(x["prediction"]) - 2))
                    ).values()
                )
                for x in records[variant, seed]["examples"]
            )
            for seed in SEEDS
        ]
    summary["retrieval"] = baseline["metrics"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, variant in zip(axes, VARIANTS):
        for seed in SEEDS:
            hist = json.loads(
                (ROOT / "runs" / variant / f"seed-{seed}" / "history.json").read_text()
            )
            ax.plot(
                [x["epoch"] for x in hist],
                [x["validation_nll"] for x in hist],
                label=f"seed {seed}",
            )
        ax.set(title=variant, xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Validation token NLL")
    fig.tight_layout()
    fig.savefig(out / "validation.png", dpi=160)
    plt.close(fig)
    lines = [
        "# 英中翻译实验",
        "",
        "三组架构、三个种子；同一锁定测试集。数值为语料级指标在训练种子间的均值与样本标准差。",
        "",
        "| 模型 | 参数量 | BLEU ↑ | chrF ↑ | 最佳验证轮次 |",
        "|---|---:|---:|---:|---|",
    ]
    for name in VARIANTS:
        r = summary[name]
        lines.append(
            f"| {name} | {r['parameters']:,} | {r['bleu']['mean']:.2f} ± {r['bleu']['sample_sd']:.2f} | {r['chrf']['mean']:.2f} ± {r['chrf']['sample_sd']:.2f} | {r['selected_epochs']} |"
        )
    lines.append(
        f"| TF-IDF retrieval | — | {baseline['metrics']['bleu']:.2f} | {baseline['metrics']['chrf']:.2f} | — |"
    )
    lines += [
        "",
        "![Validation](validation.png)",
        "",
        "## 位置编码的配对差值",
        "同一种子下主模型减去无位置编码模型。位置编码之外的配置、初始参数和数据批次顺序相同；隐藏状态不同会导致后续梯度不同。",
        "",
        "| Seed | ΔBLEU | ΔchrF |",
        "|---|---:|---:|",
    ]
    for seed in SEEDS:
        a, b = (
            records["transformer", seed]["metrics"],
            records["no-position", seed]["metrics"],
        )
        lines.append(
            f"| {seed} | {a['bleu']-b['bleu']:+.2f} | {a['chrf']-b['chrf']:+.2f} |"
        )
    examples = records["transformer", 42]["examples"]
    breakdown = {}
    for label, lo, hi in [("short", 0, 8), ("medium", 9, 16), ("long", 17, 10000)]:
        rows = [x for x in examples if lo <= x["source_pieces"] <= hi]
        if rows:
            breakdown[label] = {
                "n": len(rows),
                **scores(
                    [x["prediction"] for x in rows], [x["reference"] for x in rows]
                ),
            }
    (out / "length-breakdown.json").write_text(json.dumps(breakdown, indent=2))
    lines += [
        "",
        "## 耗时与生成诊断",
        "每列按种子42、43、44排列。训练秒数不含暂停时间；同机并发运行，不是独占硬件测速。重复计数指译文中至少一个字符三元组出现三次及以上，可能包含正常重复。",
        "",
        "| 模型 | 训练秒数 | 达到72子词上限的句数 | 重复句数 |",
        "|---|---|---|---|",
    ]
    for name in VARIANTS:
        r = summary[name]
        lines.append(
            f"| {name} | {[round(t,1) for t in r['training_seconds']]} | {r['generation_limits']} | {r['repeated_trigrams']} |"
        )
    lines += [
        "",
        "## 句长分组",
        "主模型seed42，按英文BPE片段数划分。",
        "",
        "| 分组 | 句数 | BLEU | chrF |",
        "|---|---:|---:|---:|",
    ]
    for label, r in breakdown.items():
        lines.append(f"| {label} | {r['n']} | {r['bleu']:.2f} | {r['chrf']:.2f} |")
    lines += [
        "",
        "## 评价边界",
        "三次训练的SD不是置信区间。单参考译文、语料近似表达与规范化规则会影响指标。训练耗时是在同机并行实验时测得，不能当作独占硬件的吞吐基准。未使用预训练权重或测试集选模。",
    ]
    lines += ["", "## 本轮结论", "Transformer平均BLEU为30.45，比检索基线高1.85；chrF仅高0.57，优势有限。三个配对种子的位置编码增益均为正（BLEU +1.59至+1.93），支持位置编码在本设置中有效，但不能据此推断所有翻译任务。", "", "主模型seed42的长句组仅27句，BLEU为11.45；具体样例出现实体错译、漏译和循环重复。该模型仍是小语料上的实验实现，不具备稳定的通用翻译能力。GRU多数最佳轮次落在训练预算末尾，结果只说明当前共同预算与超参数下的表现，不构成循环架构性能上限的比较。"]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
