# Day32–38｜地图问答与文字定位

七个编号按研究内容组织，集中执行。训练和推理使用本地 SmolVLM-500M-Instruct 与 RTX 4060 Laptop GPU。实验延续 [Day31](../../Day31_地图描述和问答全量评测.md)，没有重训云端 CogVLM。

## 先看结果

- [问答结果](qa_results.csv)按题计精确匹配数，F1 为均值。500 题中基础模型答对 158 题，三次 LoRA 分别答对 168、168、166 题。[重采样](qa_bootstrap.csv)按图分组，对三次平均变化估计区间。
- [文字与方向](word_summary.csv)按限定候选的首词得分比较。基础模型正例识别 53/54，方向词选择 58/108。对同一问题交换选项，只有 4/54 组仍选同一方向。
- [分区定位](local_summary.csv)每图一次。直接问法的 direct 列只取第一种顺序，参见[全部顺序](balance.csv)。第一项位于左侧或上方的有 26/27 张，单一顺序下固定选择左或上同样能命中 26 张。

## 判断位置的依据

在 [人工标注](anchors.csv) 中取两点间差值较大的坐标轴作为题目给定条件。输入缩放至 512 × 512 后，分别保留该轴的前 307 和后 307 像素，重叠 102 像素。其余用各通道全图均值填充。坐标不参与遮挡位置计算。

每个文字在每侧的分数为 yes 与 no 两组首词概率之比的自然对数，各组合并首字母大小写。前侧分数减去后侧分数得到 D。若 D(第一项) 大于 D(第二项)，判第一项在左或上，小于则判右或下，相等单列。仅用两个分数之差，不使用名称在清单中的先后作为位置依据。反问的方向由规则取反，所以四种顺序的 derived_hits 共用同一批预测。

基础模型在 10 张横向图上全对，17 张纵向图中错 1 张。错配图的 control_agreement 表示与原图答案一致的次数，错图并无对应方位真值。相同地区或缩放级别可能共享地物，文件和像素去重无法排除这种关联。本轮在观察直接提问结果后设计分区法，仍需独立平衡样本验证。

## 复核与重跑

从仓库根目录执行 `python runs/day32-38/verify.py`。只依赖 Python 标准库，检查三份权重的 SHA-256、问答计数、选项偏好和分区分数。无需下载基础模型。

完整重跑需按上一阶段准备 MapReader/data、MapTrain、MapEval-DB、MapEval-QA 工作表及图片，设置 SMOL_DIR 为本地模型目录。沿用上一阶段 Python 环境和原有 2023 权重、基础模型及 2023 问答记录。以下步骤会覆盖同名结果，建议在单独副本执行。训练种子同时控制初始化与样本打乱。不同设备可能有数值差异。

```powershell
python runs/day26-31/qa_inputs.py
Set-Location runs/day32-38
python inventory.py
python pairs.py
python train_seed.py 2024
python train_seed.py 2025
python seed_check.py
python qa_seed.py 2024
python qa_seed.py 2025
python qa_analysis.py
python choice.py base 2023 2024 2025
python paired.py direction base 2023 2024 2025
python paired.py labels base 2023 2024 2025
python word_probe.py
python word_summary.py
python localize.py
python local_score.py
python balance.py
```
