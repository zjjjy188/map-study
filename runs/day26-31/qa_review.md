# MapEval-QA 逐题复核

同一组 70 张图、500 道题。先按原始工作表的类别分组，再按图片文件哈希剔除重复项做敏感性检查。每个数字表示与标准答案的英文字母数字词序列完全一致的题数。[原始回答](qa_base.csv) · [增量模型回答](qa_lora.csv) · [配对变化](qa_changes.csv)

| 范围 | 题数 | 基础模型 | 微调后 | 净变化 |
| --- | ---: | ---: | ---: | ---: |
| 地理对象 | 191 | 70 | 76 | +6 |
| 空间关系 | 151 | 28 | 31 | +3 |
| 地图符号 | 105 | 28 | 29 | +1 |
| 内容存在性 | 53 | 32 | 32 | 0 |
| 全部 | 500 | 158 | 168 | +10 |
| 排除重叠 | 477 | 150 | 159 | +9 |

## 回看原图

以下行号来自城市组工作表，第一行为表头。五个例子均在本地对照原图重新检查过。

| 行号和图片 | 所问内容 | 基础模型 → 微调后 | 图面依据 |
| --- | --- | --- | --- |
| 18 · [12_2](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-QA/Urban/Map/12_2.jpg) | Bronx Riv Pkwy 附近的公园 | Kingsbridge → Van Cortlandt Park | 图上方有绿色公园名，Kingsbridge 是左侧地名 |
| 81 · [14_108](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-QA/Urban/Map/14_108.jpg) | 中部街道 | E 79th St → East River | 中部道路有 E 79th St，East River 标在河面上 |
| 145 · [15_547](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-QA/Urban/Map/15_547.jpg) | 区域名 | WEST VILLAGE → WASHINGTON | 图右的区域名被裁切，Washington 出现在街道标记附近。这里仅确认匹配由对转错，无法从裁剪图读全区域名 |
| 190 · [15_842](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-QA/Urban/Map/15_842.jpg) | 顶部道路 | 116th Ave → Auto Parts | 道路名在左上，Auto Parts 位于左侧中下部 |
| 400 · [16_899](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-QA/Urban/Map/16_899.jpg) | 3rd St 附近公司 | Parts → Nathel & Nathel | 公司名就在 3rd St 下方，左侧只露出另一处标注的局部 |

## 对照与不确定性

- 正确图片换成同组另一张图片后，两个模型均命中 39/500。存在性问题中，微调模型有 34/53 道在换图后仍输出相同文字。这些题可能受答案偏好影响，单次错配不能区分原因。
- 两个模型在 155 道题上同时命中，329 道同时未命中。13 道新增、3 道失去完全匹配。拼写补全也会改变分数，例如第 223 行 Huddleston 与 Huddlestone 只差一个字母。
- [按图聚类重采样](qa_intervals.csv)所得完全匹配率增量的 95% 区间约为 +0.41 至 +3.63 个百分点。词级 F1 增量约为 +1.03 个百分点，区间约为 −0.23 至 +2.29 个百分点。两种规则对改善幅度的判断不同，不能凭此断言所有能力均提升。
