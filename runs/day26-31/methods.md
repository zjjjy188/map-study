# Day26–Day31 实验复核说明

本轮在本地使用 [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct)，图像与文本来自 [MapReader 公开版本](https://github.com/AGI-GIS/MapReader/tree/4d6d4598cb3fbbb9376ff5bd6c62fde344c2dd23)。本轮没有使用作者的 MapReader 权重，也没有重新运行此前的 CogVLM 检查点。

## 复跑顺序

在仓库根目录运行。恢复已发布增量时跳过 train.py。若重新训练，请在独立副本内操作，避免覆盖现有 CSV、校验值及增量权重。不同硬件和软件版本可能造成小幅分数变化。

- 原图和问答表保持原目录结构，放在仓库根目录的 MapReader 下。仓库已有 200 对训练描述、250 张评测清单以及十图试跑清单。
- 本地模型环境为 Windows、RTX 4060 Laptop、Python 3.10、PyTorch 2.6.0+cu124、Transformers 4.57.6、Pillow 12.3.0。用环境变量 SMOL_DIR 指向完整基础模型目录。基础权重与增量的 SHA-256 见 [train.json](train.json)。
- 问答输入转换需要 openpyxl。自动描述评分另用 Java 17 和 pycocoevalcap 1.2，详见[原计分环境](../../report/environment.txt)。本次用独立的 Python 3.14 处理表格和评分，避免影响训练环境。

### 视觉输入、训练、生成

```bash
python runs/day26-31/vision.py
python runs/day26-31/train.py
python runs/day26-31/describe.py first
python runs/day26-31/first_summary.py
python runs/day26-31/describe.py captions
python runs/day26-31/repeat_control.py
```

```mermaid
flowchart TD
 A[512 × 512 单图] --> B[视觉编码器 1024 个图块向量]
 B --> C[连接层合并为 64 个位置]
 C --> D[拼入文本序列]
 P[用户指令和对话模板] --> D
 D --> E[SmolVLM 语言模型]
 E --> F[预测回答序列]
 F --> G[仅对答案及结束符计算交叉熵]
 G --> H[更新 32 层 Q 与 V 的 LoRA 参数]
 H --> I[重新载入并逐项比较增量]
 I --> J[固定样本对照基础模型]
```

使用单图输入并关闭自动切图。训练时基础参数冻结，新增低秩分支为 float32，原网络用 BF16。AdamW 更新仅涉及低秩分支，损失在每个微批次内按有效词元取平均，再累积四个微批次。不同批次的损失不能当作同一验证集上的改善。

### 描述评分

```bash
python runs/day26-31/caption_scores.py base
python runs/day26-31/caption_scores.py lora
python runs/day26-31/prompt_check.py
```

- A 为带句点的原指令，运行 250 张。B 在助手回答前预填英文句首，C 明确要求两项可见特征和相对位置，D 在 A 的基础上禁止重复四元词元序列。B、C、D 只覆盖固定十图。D 是观察到长输出后追加的探索性条件。
- 四组均为贪心生成，最多 256 个新 token。B 不把给定句首算作预测。A、B、C 的原文在 captions 文件，D 在 repeat 文件。stopped 表示生成了结束符。没有结束符的答案按实际截断文本计分。
- BLEU、METEOR、CIDEr 复用[此前评分器](../../report/score.py)，均乘 100。每个子集独立计分，CIDEr 的文档频率和长度惩罚受候选集影响。C 改变了任务要求，长篇参考文本对它并不公平。
- repeat4 为英文分词后的四词片段重复比例，计算为 1 减去不同四词片段数除以总片段数，不足四词记零。该分词与解码时限制的模型 token 不同。城市对象匹配只查既定地名或编号字符串，Thompson Rd 允许 Road 写法。它不判断图面真伪和关系。两张乡村图不参加这一辅助指标。

### 地图问答

```bash
python runs/day26-31/qa_inputs.py
python runs/day26-31/qa.py
python runs/day26-31/qa_summary.py
python runs/day26-31/changes.py
```

读取 MapEval-QA 城市表 400 行、乡村表 100 行，忽略空白行，row 是原 Excel 行号。qa_inputs.py 生成本地 .venv/questions.json。每道题末尾追加 Answer briefly.，每次最多 32 个新 token。模型仅接收图片和问题。错图对照按城乡分组，按图片文件名排序后循环替换为下一张不同的图片，保留原题和答案。只做一次固定替换，不代表所有错配方式。

EM 按小写英文字母和数字组成的词序列完全相同计 1。F1 按词频交集计算每题的 2 × 重合词数 / 两边总词数，再求均值。EM 可能把同义回答判错，F1 也可能给方向相反的句子高分。两项都是本地实现。四类题依照论文表 1 和工作表编号对应地理对象、空间关系、地图符号和内容存在性。clean 按原题图文件哈希排除重叠。统计区间按地图整组有放回抽样 5,000 次，重算题目加权差值的 2.5% 和 97.5% 分位附近值，仅反映当前样本和本次训练的变化。

### 图文检索和导航

按 [CLIP 依赖说明](../../report/clip.md)准备模型目录。导航复核使用 MapBench 作者的[示例 JSONL](https://github.com/taco-group/MapBench/blob/main/logs/google_map.jsonl)，下载为 .venv/mb-example.jsonl。脚本会核对 Git 文件标识。只分析作者日志，不执行外部程序。

```bash
python runs/day26-31/retrieve.py .venv
python runs/day26-31/retrieve.py .venv --windows
python runs/day26-31/navigation.py .venv/mb-example.jsonl
```

检索成功指正确配文或图片位于前 k 名。all、clean、Urban、Rural 各自重新建立候选集，不能忽略候选数量直接比较城乡难度。导航检查只核对名称衔接与端点，不重新计算路网距离。[作者评测程序](https://github.com/taco-group/MapBench/blob/main/eval.py)中 path_score 是投影路径距离与基准距离之比。
