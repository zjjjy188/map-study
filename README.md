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
- [Day31　地图描述和问答全量评测](Day31_地图描述和问答全量评测.md)
- [Day32　跨地区地图样本筛选](Day32_跨地区地图样本筛选.md)
- [Day33　地图文字定位与双向方位题构建](Day33_地图文字定位与双向方位题构建.md)
- [Day34　方位选择题与选项偏差](Day34_方位选择题与选项偏差.md)
- [Day35　文字识别与方向判断分离实验](Day35_文字识别与方向判断分离实验.md)
- [Day36　两次独立微调与参数更新对照](Day36_两次独立微调与参数更新对照.md)
- [Day37　多种子地图问答与按图重采样](Day37_多种子地图问答与按图重采样.md)
- [Day38　地图文字分区定位与顺序偏差复核](Day38_地图文字分区定位与顺序偏差复核.md)

## 实验资料

### Day32–Day38｜多种子问答和地图文字定位

在 500 道地图问答中，基础模型精确命中 158 题，三次 LoRA 分别命中 168、168、166 题。另用 27 张图检查方向词顺序偏差和分区定位。详见[实验方法与限制](runs/day32-38/methods.md)、[问答结果](runs/day32-38/qa_results.csv)、[逐图定位](runs/day32-38/local_detail.csv)和[离线核验](runs/day32-38/verify.py)。

### Day26–Day31｜本地 SmolVLM 对照

用 200 对地图图文训练语言侧 LoRA，比较加载前后的结果。训练和评测于 2026-12-23 集中进行，按六个学习单元分别记录。

| 任务 | 基础模型 | 微调后 |
| --- | ---: | ---: |
| 250 张描述，BLEU-4 × 100 | 4.18 | 6.67 |
| 250 张描述，METEOR × 100 | 17.31 | 15.70 |
| 500 道问答，文本完全匹配 | 158 | 168 |
| 排除与训练图重复的题目，477 道 | 150 | 159 |

[复跑说明](runs/day26-31/methods.md) · [增量权重](runs/day26-31/adapter.safetensors) · [基础模型评分](runs/day26-31/scores_base.csv) · [微调后评分](runs/day26-31/scores_lora.csv) · [问答反例](runs/day26-31/qa_review.md)

用 Python 3.10 或以上在根目录运行 `python runs/day26-31/verify.py` 可核查记录数、参数文件摘要、问答分组和检索统计，无需 GPU。

### Day17–Day25｜云端 CogVLM 试跑与离线分析

[十图原始预测](runs/mapeval-db/pilot-10.results.zip) · [逐图复核](runs/mapeval-db/pilot-review.md) · [评分和对照结果](report/results.md) · [复现步骤](report/reproduce.md) · [文献笔记](report/reading.md)

CogVLM 公开子集实验使用 200 对图文训练，已完成十图试跑。原指令下模型直接结束，追加句首后能生成短句，未命中预选关系。CogVLM 的全量评测和云端首步分数核查仍待完成。

## 无需租用 GPU 的复核

在仓库根目录用 Python 3.10 或更高版本运行。下面两条命令只依赖标准库，核验已归档的结果并重新计算词汇重排分布。自动指标、原图核查和云端恢复条件见[复现指南](report/reproduce.md)。

```bash
python report/pairing.py
python report/verify.py
```

## 研究来源和范围

[MapReader 论文](https://doi.org/10.1080/13658816.2025.2455112) · [作者仓库](https://github.com/AGI-GIS/MapReader/tree/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23) · [科研训练计划](科研训练_十天计划.md)

这是基于公开子集的阶段性研究。实验执行、脚本、分析和记录使用了 AI 辅助。仓库没有作者完整训练数据、论文权重或云端训练补丁。当前的自动计分、预选事实判据和重排分析为项目自编。

## 早期学习环境

本地环境为 Python 3.10、PyTorch 2.6.0+cu124、CUDA 12.4 和 RTX 4060 Laptop 8 GB。可运行 [check_env.py](check_env.py) 对照[早期检查记录](env_check_log.txt)。云端版本见[独立环境清单](report/environment.txt)。

```bash
conda activate map-study
python check_env.py
```

