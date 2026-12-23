# map-study

地图视觉语言模型科研训练记录。每篇日志按今日完成内容、遇到的问题、解决情况和明日计划整理。Day 编号沿用学习顺序，补记的实验时间见各篇正文。

## 科研训练日志

- [Day15　本地视觉语言模型首次推理](Day15_本地视觉语言模型首次推理.md)
- [Day16　云端环境搭建与数据对接检查](Day16_云端环境搭建与数据对接检查.md)
- [Day17　MapReader 单卡短训练与增量权重保存](Day17_MapReader单卡短训练与增量权重保存.md)
- [Day18　MapReader 权重恢复与单图推理](Day18_MapReader权重恢复与单图推理.md)
- [Day19　单样本微调与推理对照](Day19_单样本微调与推理对照.md)
- [Day20　公开样本微调与检查点验证](Day20_公开样本微调与检查点验证.md)
- [Day21　MapEval十图提示对照](Day21_MapEval十图提示对照.md)
- [Day22　地图对象与空间关系复核](Day22_地图对象与空间关系复核.md)
- [Day23　训练标签与空输出排查](Day23_训练标签与空输出排查.md)
- [Day24　描述评分与词汇重排实验](Day24_描述评分与词汇重排实验.md)
- [Day25　CLIP检索与地图方位判断](Day25_CLIP检索与地图方位判断.md)
- [Day26　视觉特征与首词分布](Day26_视觉特征与首词分布.md)
- [Day27　公开地图样本LoRA微调](Day27_公开地图样本LoRA微调.md)
- [Day28　首词概率与提示标点对照](Day28_首词概率与提示标点对照.md)
- [Day29　地图描述提示与重复生成对照](Day29_地图描述提示与重复生成对照.md)
- [Day30　地图检索与导航路径核验](Day30_地图检索与导航路径核验.md)

## 实验资料

[十图原始预测](runs/mapeval-db/pilot-10.results.zip) · [逐图复核](runs/mapeval-db/pilot-review.md) · [评分和对照结果](report/results.md) · [复现步骤](report/reproduce.md) · [文献笔记](report/reading.md)

公开版使用 200 对图文训练，已完成十图试跑。原指令下模型直接结束，追加句首后能生成短句，未命中预选关系。全量 250 张评测和云端首步分数核查仍待完成。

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

