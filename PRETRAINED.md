# Marian 英中微调

模型：Helsinki-NLP/opus-mt-en-zh（Apache-2.0）。固定版本 `408d9bc410a388e1d9aef112a2daba955b945255`。

采用原有27,140句训练集、1,500句验证集与1,500句测试集。全参数微调3轮，AdamW学习率2e-5、batch 8、梯度裁剪1.0、种子42。源句添加模型要求的`>>cmn_Hans<<`目标语言标记，采用模型自带的SentencePiece。以验证token NLL选择检查点，包含未微调模型作为候选；测试集不参与选模。两组使用相同的beam 4与96新token上限，并将输出统一转换为简体。

```sh
pip install -r requirements.txt -r requirements-pretrained.txt
python finetune.py --device mps --revision 408d9bc410a388e1d9aef112a2daba955b945255
```

`runs/pretrained`记录固定协议、验证历史、微调前后预测与指标。输出目录必须为空，防止覆盖既有实验。模型权重不进入Git。

原模型采用OPUS数据，官方模型卡包含Tatoeba评测。本项目无法排除预训练数据与当前语料重叠，因此这是一组固定数据上的微调对照，不是严格的未见语料泛化评测，也不能将与从零训练模型的分差全部归因于模型结构。

模型卡：https://huggingface.co/Helsinki-NLP/opus-mt-en-zh

微调脚本默认使用CPU；上述命令使用Apple MPS，需要支持Metal的Mac。临时环境只用于本次执行，复现时请使用独立虚拟环境。每轮保存`last.pt`训练状态，当前命令不自动续跑；不要向已有输出目录重复启动。

## 本轮结果

完整数值见[微调报告](reports/PRETRAINED_RESULTS.md)。BLEU从44.17提升至50.96，chrF从37.63提升至43.67；验证集选中第一轮。

```sh
python translate_pretrained.py "I would like a cup of coffee."
python report_pretrained.py
```
