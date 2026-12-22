# 实验记录与复核入口

## 证据范围

| 阶段 | 实际证据 | 可复核的范围 |
| --- | --- | --- |
| 训练 | [Day 17](../Day17_MapReader单卡短训练与增量权重保存.md) 与第 25 步归档路径 | Day 17 是早期 10 步流程。公开版 25 步的运行终端确认保存成功，完整日志和权重仅在云端留过记录 |
| 恢复 | [Day 18](../Day18_MapReader权重恢复与单图推理.md)、[十图终端](../runs/mapeval-db/pilot-ab-terminal.png) | 加载代码核对 797 项。不能据此认定每层均学到了正确语义 |
| 预测 | [固定结果包](../runs/mapeval-db/pilot-10.results.zip) | 10 张图的 A、B 和 A 复跑共 30 条。归档 SHA-256 为 `8b2b887dc6c3d6d1ac8d7f93291778a34265fde556a736dd62bb6844d37345c3` |
| 评测 | [逐图表](paired.csv)、[人工判据](../runs/mapeval-db/pilot-review.md)、[计分代码](score.py) | 仅十图。共 250 张的清单和去重后的 247 张清单都不代表已完成推理 |
| 阻塞 | 本仓库不含云端 25 步检查点、修改后的训练读取器、SAT 补丁原件或完整日志 | 未核验云端批次、首步分数和全量成绩。未取得作者 2,000 对训练数据或论文权重 |

## 只用仓库复查

在仓库根目录用 Python 3.10 或更高版本运行。以下前两条只用标准库，重新核对归档、计算组内重排分布、独立穷举复算，并去掉 11 个常用词再做一次。

```bash
python report/pairing.py
python report/verify.py
```

如要重算英文描述指标，在独立环境中安装 NumPy 和 pycocoevalcap 1.2，并使 Java 17 的 java 命令可用。无需 GPU。计分器使用包内 Stanford PTBTokenizer 和 METEOR 的 Java 程序。

```bash
python -m pip install numpy pycocoevalcap==1.2
java -version
python report/score.py
```

每图一个英文参考，原始描述替换换行后经 PTB 小写分词和标点过滤。只计实际生成的续文，B 的预填文本不参加评分。A 全空组按本项目约定将六项指标置零，缺记录、重复记录和与归档结构不符的答案会中止。BLEU 为语料级 1–4 元精度及长度惩罚，METEOR 使用英文归一化及整组 EVAL，CIDEr 每个子集独立估计文档频率。各值乘 100，合并组从十条重新计算。小样本 CIDEr 对参考集合特别敏感。论文 §5.1 未提供足以核实逐项实现一致的参数，不能把这些值直接当作作者榜单成绩。

## 使用原图与分词器复查

将[上游版本](https://github.com/AGI-GIS/MapReader/tree/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23)放在仓库根目录的 MapReader 下。准备 Vicuna 1.5 7B 的 tokenizer.model。模型、图集与第三方库不随本仓库发布。

```bash
python -m pip install sentencepiece
python report/audit.py transfer/vicuna-7b-v1.5-tokenizer/tokenizer.model
```

已有 PyTorch、NumPy、Transformers 和 SentencePiece 的环境中，可运行 `python report/context.py transfer/vicuna-7b-v1.5-tokenizer` 复核上游语言处理器。该步骤需要完整的分词器目录。本地对 200 条样本逐项检查有效标签、视觉掩码、位置和因果掩码，结果与旧表一致。带句点上下文长 1,240，去句点后为 1,239，所去末尾编号为 29889。这只能确认输入有差别。[检查结果](context.json)

运行 `python report/calibrate.py` 可在计分环境重算完整参考和等长截短对照。[CLIP 对照复跑说明](clip.md)另列。

对 200 张训练图与 250 张评测图逐文件计算 SHA-256。相同文件从干净子集排除，近似裁剪和邻近地理区域仍可能重复。覆盖表中 same_train_image 非空的三行均属城市组，剩 197 城市和 50 乡村。参考长度不计 EOS。清单的 reference 字段仅供评测，归档推理代码只取图片和提示。

## 结构和配置

```mermaid
flowchart TD
  A[MapTrain 图像和描述] --> B[dataset.py 读取与配对]
  B --> C[language.py 提示、掩码与标签]
  B --> D[EVA2-CLIP-E 视觉编码]
  D --> E[视觉专家与 Vicuna]
  C --> E
  E --> F[finetune_demo.py 移位交叉熵]
  F --> G[DeepSpeed 及 SAT 保存增量]
  G --> H[infer_map.py 恢复与推理]
  I[MapEval-DB 图像及 A/B 提示] --> H
  H --> J[JSONL 生成记录]
  J --> K[score.py 文本评分]
  J --> L[逐图对象和关系复核]
  J --> M[pairing.py 组内重排]
```

| 设置 | 论文 §4.2 | 公开版已知设置 |
| --- | --- | --- |
| 数据和迭代 | 2,000 对，1 轮 | 200 对，25 次更新，无法从步数确认每张图都被读到 |
| 硬件 | 4 张 A100 | 1 张 L40S 48 GB |
| LoRA rank | 8 | 8 |
| 批量与学习率 | 8，1e-5 | 启动配置为每卡 1，累积 8，1e-5，待日志复核 |
| 最大训练长度 | 2,048 | 1,536，另设推理最多 160 个新 token |

[环境摘录](environment.txt)仅列与实验相关的软件版本。云端修复过 libcurand.so.10 的动态库路径，并在 SAT 保存时启用 exclude_frozen_parameters。公开仓库的示例数据读取器与云端修改版存在差异，不能直接把原版当成本次训练代码。

## 云端复跑条件与命令

仅在恢复已有模型、环境、训练补丁与第 25 步权重后执行。以下命令从云端 MapReader 根目录开始，先把归档中的 infer.py、pilot-10.json 和本仓库 probe.py 放入 runs/pilot-ab。不要覆盖已有实验结果。路径按归档设置，使用 torch 环境和单卡。

```bash
cd /data/coding/MapReader
delta=runs/mapreader-public200-09Gijs/checkpoints/finetune-cogvlm-base-490-12-08-13-07/25/mp_rank_00_model_states.pt
test -r "$delta" && torchrun --standalone --nproc_per_node=1 runs/pilot-ab/infer.py --delta "$delta" --lora-rank 8 --manifest runs/pilot-ab/pilot-10.json --paired --output runs/pilot-ab/recheck.jsonl
```

[首步诊断](probe.py)是新准备的脚本，尚未在 SAT 云端实跑。固定一张训练图和一张评测图，比较基础与增量模型，并把末尾句点作为独立变量。论文 §5.1.1 的排版将句点放在引号外，已有实验采用带句点的字符串。标点影响尚无实测结论。

```bash
torchrun --standalone --nproc_per_node=1 runs/pilot-ab/probe.py --delta "$delta" --output runs/pilot-ab/first-token.jsonl
```

验收应有 2 张图 × 2 个模型状态 × 2 个提示版本共 8 条。先核对最高分词与实际生成编号，再看 The 分数减去 EOS 分数的变化。两次均输出 EOS 仍可能有分差变化。若最高分与实际返回不一致，先查并列分、生成策略和截取位置。若分差几乎不变，检查真实批次标签、优化器更新和加载参数。以上均为待检验假设。
