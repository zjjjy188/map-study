# Day18｜MapReader 权重恢复与单图推理

日期：2026-12-02。

## 今日完成内容

- 在趣算云恢复 `/data`，确认基础模型、分词器、增量检查点及 SAT 保存补丁均保留。
- 加载 `cogvlm-base-490`，重建语言和视觉两处 rank 10 的 LoRA。核对了增量检查点 797 个条目的名称、形状和加载后数值，其中 796 个名称与可训练参数日志匹配。
- 在同一个进程中先运行基础模型，再加载增量权重运行微调模型。使用公开训练样本 `12_38.jpg` 做功能验证，两个模型都生成了包含 `Lincoln Commons` 的短标题。
- 用评估图 `16_899.jpg` 做了一次对照，退出码为 0。本地 200 张训练图中没有与评估图内容完全相同的文件。人工核对记录包括 Hunts Point Riverside Park、Avenue A、3rd St、Drake St 和两个停车标志。

## 遇到的问题

- 最初的推理脚本缺少生成缓存，报错 `KeyError: 'mem_kv'`。
- 两个模型在原训练指令后都立即生成结束符。改用图片续写或描述前缀后，模型能识别 `Lincoln Commons`，但输出只覆盖少量地图信息，且不同提示给出的州名不一致。
- 两个模型在城市评估图上生成了相同的图像续写，都读出 3rd St，也都写了图中没有标出的 Hunts Point Ave。微调模型在额外提示下提到一处停车场，但缺少同提示的基础模型对照，无法判断是否来自微调。

## 解决情况

- 加入 SAT 的自回归缓存，复用 MapReader 自带的评估生成函数，只解码新生成的 token。云端复跑退出码为 0，详细描述的质量仍待验证。
- 云端脚本为 `/data/coding/MapReader/runs/day18/infer_map.py`，输出与详细日志分别为同目录下的 `map_inference_result.json` 和 `map_inference_detail.log`。本地保留[脚本备份](runs/day18/infer_map.py)和[验证截图](runs/day18/inference-proof.png)。
- 恢复云端数据后，复跑命令为 `cd /data/coding/MapReader && torchrun --standalone --nproc_per_node=1 runs/day18/infer_map.py`。
- 城市样本结果单独保存在云端同目录的 `map_inference_16_899.json`，日志为 `map_eval_16_899.log`。

## 明日计划

- 选少量带清楚标注的地图，用同样的提示和生成设置对比两种模型，核对地名、道路和空间关系。
- 逐图记录识别正确、遗漏和无图面依据的内容，再决定优先调整提示还是扩大训练规模。
