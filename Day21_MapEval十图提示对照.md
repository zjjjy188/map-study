# Day21｜MapEval十图提示对照

日期：2026-12-13，依据归档的推理记录整理。

## 今日完成内容

- 从 MapEval-DB 选取 8 张城市图和 2 张乡村图。A 组使用 `This is a map. Describe its content in detail.`，B 组在句末追加 ` The map depicts`，然后复跑 A 组。
- 固定图像顺序、第 25 步增量权重、随机种子 2023 和最多 160 个新 token。[结果包](runs/mapeval-db/pilot-10.results.zip)共保存 30 条记录。

## 遇到的问题

- 第一次启动时找不到 `runs/pilot-ab/infer.py`。检查云端目录后发现只上传了压缩包。运行成功后，原指令下十张图的输出仍全部为空。

## 解决情况

- 解压并确认脚本路径后完成推理。A 组两轮的 token 序列逐图相同，均只有结束符 `[2]`。B 组 10 张都有续文，平均生成 10.5 个正文 token。预填的英文句首不计入答案。
- [逐图长度图](runs/mapeval-db/pilot-ab.png)显示了两组差别。复跑使用相同图片，独立样本仍只有 10 张。

## 明日计划

- 逐图核实生成内容是否提到了图上指定对象和相对位置。
