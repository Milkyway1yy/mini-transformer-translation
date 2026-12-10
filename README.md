# Mini Transformer Translation

**从注意力到翻译 · Build the mechanism, inspect the behavior**

不调用 nn.Transformer 的小型英中翻译学习项目。显式实现多头缩放点积注意力、正弦位置编码、编码器、解码器、源序列 padding mask 与目标因果 mask。

```text
English → word tokens → Encoder ────────────┐
                                           ↓ cross-attention
Chinese prefix → character tokens → Decoder → next character
```

## 运行

本机已经用 Python 3.9.6 / PyTorch 1.12.0 验证。已有 D2L 环境可直接使用；独立安装时执行：

```sh
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
```

这是匹配旧版 D2L 的参考环境，不宣称支持任意新版 Python。数据在本地生成，无需联网下载；模型权重不提交 Git，运行训练命令即可生成。

```sh
python train.py --epochs 100
python train.py --translate "you like coffee"
# 自备有使用许可的双语 TSV，每行 English<TAB>Chinese，无表头
python train.py --data data/pairs.tsv --epochs 100 --output custom-results
```

## 实测样例

默认语料是本项目原创的 96 条模板组合句，仅含 4 个主语、3 个动词和 8 个宾语。训练/验证/测试划分为 72/12/12，按英文源句分组防止重复源句跨集合。词表仅从训练集建立。

本次留出集 exact-match 为 **12/12**。这是同一有限语法内的新组合测试，**不是开放领域翻译准确率**。

| English | Reference | Prediction |
|---|---|---|
| you like coffee | 你喜欢咖啡 | 你喜欢咖啡 |
| i see coffee | 我看见咖啡 | 我看见咖啡 |
| we want flowers | 我们想要花 | 我们想要花 |
| you see tea | 你看见茶 | 你看见茶 |
| i see flowers | 我看见花 | 我看见花 |
| i want books | 我想要书 | 我想要书 |
| they like dogs | 他们喜欢狗 | 他们喜欢狗 |
| they like water | 他们喜欢水 | 他们喜欢水 |
| they see coffee | 他们看见咖啡 | 他们看见咖啡 |
| i like coffee | 我喜欢咖啡 | 我喜欢咖啡 |
| i see tea | 我看见茶 | 我看见茶 |
| you see books | 你看见书 | 你看见书 |

## 实现细节

- 2 层编码器 + 2 层解码器，d_model=48，4 heads，FFN=192，Pre-LayerNorm。
- 训练时 teacher forcing，忽略 padding 的交叉熵，Adam，梯度裁剪；按验证损失选择检查点。
- 推理时贪心解码，遇到 EOS 停止，最多 40 步。输入区分大小写，英文用空格分词，中文逐字符分词。
- 测试验证“修改未来 token 不影响过去输出”和“增加源 padding 不改变预测”。
- 自备语料会包含未知词问题；尚未实现子词分词、beam search、BLEU、注意力可视化或开放语料评测。

原始日志与全部样例：[metrics.json](results/metrics.json)。下一步先加入有许可的真实语料与 BLEU/chrF，再做模型对比。[学习路线](LEARNING.md)。

## 参考

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [D2L 中文 v2](https://zh-v2.d2l.ai/)

代码为 AI 辅助实现并本机测试的教学版本；数据为原创模板句，MIT 许可。
