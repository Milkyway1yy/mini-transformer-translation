# English–Chinese Translation

从注意力GRU与Transformer的架构对照，到Marian预训练模型微调。在同一套英中句对划分上记录训练、验证选模和最终评价。

## 实验结果

27,140句训练 · 1,500句验证 · 1,500句测试。指标使用SacreBLEU，中文BLEU采用zh分词。

### 从零训练：三种子对照

| 模型 | BLEU ↑ | chrF ↑ |
|---|---:|---:|
| TF-IDF检索 | 28.60 | 25.73 |
| Attention GRU | 14.77 ± 0.23 | 14.21 ± 0.12 |
| Transformer，无位置编码 | 28.65 ± 0.26 | 25.01 ± 0.20 |
| Transformer | **30.45 ± 0.45** | **26.30 ± 0.38** |

每组20轮、种子42/43/44；±为样本标准差。位置编码在三个配对种子中都带来正向增益。[完整实验](reports/RESULTS.md)

![Validation curves](reports/validation.png)

### 预训练迁移：Marian微调

| 模型 | BLEU ↑ | chrF ↑ |
|---|---:|---:|
| 原始Marian英中模型 | 44.17 | 37.63 |
| 微调后 | **50.96** | **43.67** |
| 微调带来的变化 | **+6.79** | **+6.03** |

单种子、3轮全参数微调，验证集选中第一轮；两组均使用beam 4。后续两轮验证损失回升，最终采用第一轮检查点。[微调报告](reports/PRETRAINED_RESULTS.md) · [配置与复现](PRETRAINED.md)

这两阶段的预训练语料、模型规模、分词与解码不同，不能将跨阶段分差视为单一改动的收益。Marian预训练数据与Tatoeba的重叠无法排除，本项目不将它作为严格的未见数据基准。

## 数据

Tatoeba英中句对，经ManyThings整理。原始32,028行，清洗后按英文分组划分为27,140条训练句、1,500条验证句和1,500条测试句。

英文做NFKC规范化和小写处理，标点与数字变体放在同一分组。中文用OpenCC转换为简体。同组保留一个确定的参考译文。尚未做语义级去重，主题和近似表达仍可能跨集合。

最终测试集从此前未使用的英文分组中抽取；不复用旧实验已评测的1,200句测试集。从零训练实验两侧独立训练4,000词表的SentencePiece BPE，只使用训练句；Marian使用其自带分词器。数据来源、压缩包和划分校验值保存在数据清单中。

## 对照

| 模型 | 编码器 | 解码器 | 对照目的 |
|---|---|---|---|
| Attention GRU | 2层单向GRU | 单层GRUCell + 加性注意力 | 循环结构基线 |
| Transformer | 2层、4头 | 2层、4头 | 主模型 |
| No position | 与主模型相同 | 与主模型相同 | 仅移除正弦位置编码 |

共同设置：隐藏维度128、Dropout 0.15、batch 96、20轮、标签平滑0.1、梯度裁剪1.0。AdamW，400步预热，随后逆平方根衰减。参数量和耗时分别报告，GRU与Transformer不宣称参数量完全匹配。位置编码两组拥有逐元素相同的初始参数。

种子42、43、44。每次按验证集token NLL选择检查点，全部九次训练完成并封存权重后才进行测试。训练NLL含标签平滑，验证NLL不含，二者数值不应直接比较大小。

## 运行

建议使用独立Python 3.13环境。

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -fL https://www.manythings.org/anki/cmn-eng.zip -o cmn-eng.zip
python prepare_data.py --archive cmn-eng.zip --out data/cmn
python -m unittest discover -s tests -v
python run_study.py
python -m nmt.evaluate
python report.py
python translate.py 'I would like a cup of coffee.' --checkpoint runs/transformer/seed-42/best.pt
```

`prepare_data.py`默认读取随项目提供的`previous-groups/`，用于排除已接触过的英文分组。要精确复现本次划分，使用提供的旧分组清单和锁定数据版本，见DATA.md。分词器和模型不能跨数据版本混用。

单次运行：

```sh
python -m nmt.engine --config configs/transformer.json --seed 42 --out runs/transformer/seed-42
# 中断后按原配置恢复
python -m nmt.engine --config configs/transformer.json --seed 42 --out runs/transformer/seed-42 --resume
```

CPU轮末恢复已测试为与连续训练逐位一致。默认两个计算线程；从零训练结果均使用CPU。当前不承诺GPU跨平台逐位复现。

## 评价

中文BLEU使用SacreBLEU的zh分词，另报chrF及完整签名。从零训练模型使用贪心解码，最多72个子词。非神经基线用训练句的TF-IDF子词余弦相似度检索中文译文。

报告包含三种子的均值与样本标准差、参数量、训练耗时、句长分组、重复与截断统计。单参考、语料噪声和简繁规范化都会影响指标，不能将分数等同于人工译文质量。

## 文件

- `nmt/data.py`：语料处理、划分、BPE与批处理。
- `nmt/models.py`：注意力、编码器/解码器及生成。
- `nmt/engine.py`：训练、选模与恢复。
- `nmt/evaluate.py`：封存检查、检索与测试评价。
- `configs/`：三组配置；`records/study-plan.json`：已完成实验的固定协议。
- `tests/`：因果性、padding、参数配对、小批拟合、划分与恢复测试。

参考：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)、[Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)、[SentencePiece](https://github.com/google/sentencepiece)、[SacreBLEU](https://github.com/mjpost/sacrebleu)。

## Marian 微调复现

新增Marian英中微调对照，配置与复现步骤见[PRETRAINED.md](PRETRAINED.md)。微调前BLEU为44.17，微调后为50.96（单种子）；验证集选中第一轮。详见[微调报告](reports/PRETRAINED_RESULTS.md)。不替换上述从零训练实验。

## 实验记录

`records/`保存已完成实验的配置、历史、指标和校验值，不含原始句对与权重。运行训练会在本地生成`runs/`；报告脚本读取本地完整评测输出。已发表协议放在`records/`，新运行会在根目录生成自己的协议与权重清单，避免分词器文件的路径元数据导致跨目录校验冲突。
