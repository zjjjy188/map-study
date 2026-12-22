# MapEval-DB 试跑｜逐图复核表

2026-12-13 按 [pilot-10.json](pilot-10.json) 的顺序逐张查看原图。以下 20 项是本次人工抽查预先选定的图面事实，独立于论文自动指标。位置均相对画面。已按[原始结果包](pilot-10.results.zip)核对 30 条记录的组别、图片、提示、权重路径与解码文本。

A 组使用论文原提示。B 组在 A 的末尾加一个空格及 `The map depicts`。两组使用相同的公开版第 25 步权重、图像顺序、随机种子 2023 和最多 160 个新 token。A、B 和 A 复跑分别在同一进程中依次运行。预填的前缀不计入答案。

每格依次记「对象 / 关系」，明确命中记 1，遗漏或说错记 0，允许同义表达和道路缩写。空描述记 0 / 0 并单独计入空输出。缺失记录或推理失败记待补，不能当空描述。每项按 10 张图统计。额外说错的内容另录原句和图面依据。参考文字未提到的内容仍须看图。

| 原图 | 对象 | 空间关系 | A | B |
| --- | --- | --- | --- | --- |
| [16_4007](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/16_4007.jpg) | Lake Concord | Sunset Park 标志在湖的右岸 | 0 / 0 | 0 / 0 |
| [16_3457](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/16_3457.jpg) | Thompson Rd | Thompson Rd 与 Orchard Dr 相交 | 0 / 0 | 0 / 0 |
| [16_4097](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/16_4097.jpg) | Little Wekiva River | San Sebastian Prado 位于河流左侧 | 0 / 0 | 0 / 0 |
| [15_550](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/15_550.jpg) | Peter Cooper Village | Peter Cooper Village 位于 StuyTown 上方 | 0 / 0 | 0 / 0 |
| [16_5842](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/16_5842.jpg) | 423 号道路 | Public Storage 标志在 423 号道路左侧 | 0 / 0 | 0 / 0 |
| [16_310](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/16_310.jpg) | Heather Garden | Heather Garden 标志位于 Billings Lawn 标志上方 | 0 / 0 | 0 / 0 |
| [16_1017](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/16_1017.jpg) | Harding Park Community Garden | 花园在水域右侧 | 0 / 0 | 0 / 0 |
| [14_75](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Urban/Map/14_75.jpg) | Mott Haven | Mott Haven 位于河流右侧 | 0 / 0 | 0 / 0 |
| [12_2390_1280](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Rural/Map/12_2390_1280.jpg) | 40 号道路 | 40 号道路位于画面右半部 | 0 / 0 | 0 / 0 |
| [12_2033_1175](https://github.com/AGI-GIS/MapReader/blob/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23/data/MapEval-DB/Rural/Map/12_2033_1175.jpg) | 细蓝色曲线或水系 | 蓝色线状要素横穿画面上部 | 0 / 0 | 0 / 0 |

## 12 月 13 日结果

| 组别 | 非空描述 | 预选对象命中 | 预选关系命中 |
| --- | ---: | ---: | ---: |
| A 论文原提示 | 0/10 | 0/10 | 0/10 |
| B 原提示加句首 | 10/10 | 0/10 | 0/10 |

增量权重核对通过 797 项。A 复跑与第一次生成的 token 序列有 10/10 相同。A 两遍均只输出 [2]，本地 Vicuna 分词器确认 2 为结束符。B 平均生成 10.5 个正文 token。B 组新增 10 条非空输出，预选两项的命中数均没有提高。本表只评指定内容，不能推断 B 的全部地名都错，也不能替代 250 张主评测。

### B 组逐图证据

| 图片 | JSONL 中生成的文本 | 判定依据 |
| --- | --- | --- |
| 16_4007 | a location in the United States. | 只给出国家，遗漏湖名和公园方位。 |
| 16_3457 | the location of a business. | 泛称商户，遗漏道路和交叉关系。 |
| 16_4097 | the location of a house in the United States. | 未提河流与街道的相对方位。 |
| 15_550 | the location of a property. | 未提两个社区。 |
| 16_5842 | the location of a property. | 未提道路编号和仓储标志。 |
| 16_310 | the location of the Fort Tryon Park in New York City. | 参考描述有 Fort Tryon Park，缺少预选花园及其与草坪的方位。 |
| 16_1017 | the location of a park in the Bronx. | 泛称公园，未点明社区花园或临水方位。 |
| 14_75 | the location of the Harlem River Park in New York City. | 原图可见 Harlem River Park，未提 Mott Haven 及其相对河流的位置。 |
| 12_2390_1280 | the location of the city of Santiago de Chile. | 图上可见 Capilla San Santiago Famatina，仅凭 Santiago 不能确认该城市，遗漏 40 号道路。 |
| 12_2033_1175 | the location of the village of Monclart in the province of Quebec. | 图上能看到 Monclart 字样，Quebec 缺少图上证据，遗漏蓝色曲线。 |

![A/B 逐图生成长度](pilot-ab.png)

同一进程内的 A 复跑仅验证本次设置下的输出一致性。后续已完成[本地标签核查](context-review.md)和[分组评分](../../report/results.md)。
