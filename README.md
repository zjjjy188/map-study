# MapReader 公开数据复现与地图描述实验

[八页阶段报告](report/MapReader.pdf) · [五分钟讲稿](report/talk.md) · [十项交付与答辩提纲](report/checklist.md) · [复现指南](report/reproduce.md)

**当前结论**　用公开的 200 对图文做单卡微调后，在固定的十张 MapEval-DB 地图上，原指令两轮都直接生成结束符。补上英文句首后十张图都有了续文，仍没有一条命中预选的空间关系。训练和推理流程已有记录，尚未达到论文报告的详细描述效果。

| 同一检查点 | 非空描述 | 预选对象命中 | 预选关系命中 |
| --- | ---: | ---: | ---: |
| A 原指令 | 0/10 | 0/10 | 0/10 |
| B 加入 The map depicts | 10/10 | 0/10 | 0/10 |

共 8 张城市图和 2 张乡村图。A 复跑与第一次输出的 token 序列逐图相同。B 的预填文本不参加计分。每张图只检查一个指定对象和一条指定关系，遗漏不等同于编造。

## 从证据开始

1. [实验结果和论文对照](report/results.md)包含 BLEU、METEOR、CIDEr、长度校验和 80,640 种组内配对。原始证据见[推理归档](runs/mapeval-db/pilot-10.results.zip)、[逐图预测](report/paired.csv)和[人工复核](runs/mapeval-db/pilot-review.md)。
2. [全量清单核查](report/coverage.csv)覆盖 250 张图，3 张城市图与训练图文件相同。十图试跑已避开重叠项。完整 250 张和去重 247 张的模型评测均待完成。
3. [独立 CLIP 实验](report/clip.md)中，五选一图文检索命中 5/5，方向词反转对照命中 3/4。该结果来自独立模型。
4. [训练输入与停止条件](runs/mapeval-db/context-review.md)、[代码流程及配置](report/reproduce.md)、[文献卡与导航流程](report/reading.md)、[阶段日志](report/log.md)记录方法、局限和后续实验。

## 无需租用 GPU 的复核

在仓库根目录用 Python 3.10 或更高版本运行。下面两条命令只依赖标准库，核验已归档的结果并重新计算词汇重排分布。自动指标、原图核查和云端恢复条件见[复现指南](report/reproduce.md)。

```bash
python report/pairing.py
python report/verify.py
```

## 研究来源和范围

[MapReader 论文](https://doi.org/10.1080/13658816.2025.2455112) · [作者仓库](https://github.com/AGI-GIS/MapReader/tree/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23) · [科研训练计划](科研训练_十天计划.md)

这是基于公开子集的阶段性研究。原始推理来自此前的云端实验，后续离线分析、脚本和材料整理使用了 AI 辅助。完整训练数据、论文权重和云端训练补丁未包含在仓库。本文的自动计分实现、预选事实判据和重排分析由本项目另行实现。

## 早期学习环境

本地环境为 Python 3.10、PyTorch 2.6.0+cu124、CUDA 12.4 和 RTX 4060 Laptop 8 GB。可运行 [check_env.py](check_env.py) 对照[早期检查记录](env_check_log.txt)。云端版本见[独立环境清单](report/environment.txt)。

```bash
conda activate map-study
python check_env.py
```

