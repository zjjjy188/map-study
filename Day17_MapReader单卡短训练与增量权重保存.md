# Day17｜MapReader单卡短训练与增量权重保存

日期：2026-11-26。完成公开200条地图样本上的10步短训练，增量权重保存及CPU读回检查通过；整体模型恢复与地图描述推理留待明日。

## 今日完成内容

- 在FunHPC趣算云的OBEY集群恢复数据，使用单张L40S 48GB。继续使用Python 3.10、PyTorch 2.1.0+cu121、SAT 0.4.12、DeepSpeed 0.13.1环境，并编译CPUAdam。
- 核验200张地图与CSV描述的配对，修正数据读取器：从CSV读取地图描述，指令使用 `This is a map. Describe its content in detail.`，替代文件编号标签与 `CAPTCHA:`。
- 通过HF-Mirror取得官方 `cogvlm-base-490` 基础权重，并完成SHA256校验、解压；准备Vicuna分词器。
- 将原多卡启动方式改为单卡，设置批量1、梯度累积1、BF16、ZeRO-2、优化器CPU卸载和激活检查点，保留LoRA rank 10及原代码中参与训练的视觉MLP层。
- 处理描述截断：本地对同一CSV及原文本处理器逐条检查，长度1288时200条均截断；调整到1536后200条均可完整保留。首条样本有效标签由45个增至163个；云端随后完成更长序列的单步训练。
- 完成10步训练，最后一步loss约1.537624，保存增量检查点并正常退出。CPU读回确认：文件0.96GiB、保存步数10、LoRA张量760个、视觉MLP张量36个。

## 遇到的问题

- CSV初次实际为Excel文件；正确CSV曾上传到 `Map_samples` 子目录，导致编码错误或路径不存在。终端临时赋值与编辑脚本文件也曾混淆，10步脚本初次仍保留1步参数。
- 云端直接访问Hugging Face受阻；单连接下载较慢，改用镜像和aria2多连接后下载完成。
- Shell脚本混入CRLF换行，出现多余的 `\r` 参数；设置 `warmup=0` 后，旧版SAT自动预热逻辑发生除零。
- 原序列长度包含大量视觉token，留给地图描述的空间不足，首条描述原本只保留44个正文token及结束符。
- 预计一份模型保存需30多GB，但当前DeepSpeed默认保存还包含冻结参数的额外CPU副本；剩余40GB不足，写入约39.9GiB后磁盘写满，保存失败。

## 解决情况

- 统一Shell脚本为LF，恢复 `warmup=0.02`；通过打印实际文件内容确认10步、保存间隔10步及第10步退出。将 `offload_optimizer` 移入 `zero_optimization`，确认配置被DeepSpeed识别。
- `max_length=1536` 的单步运行正常结束，峰值已分配显存约35.2GiB，耗时约10.1秒。该结果证明当前配置可在单张48GB卡上运行；未据此推断更大批量或更长序列的需求。
- 删除已校验解压的原始压缩包，以及保存失败的检查点文件；已解压的基础模型保留。清理后可用空间约67GB。
- 在当前云端torch环境的SAT保存调用中加入 `exclude_frozen_parameters=True`，保存全部可训练参数，包含LoRA与参与训练的视觉层。修改文件为 `/data/miniconda/envs/torch/lib/python3.10/site-packages/sat/training/model_io.py`，原文件备份为同路径的 `model_io.py.day17.bak`。这项本地补丁不会体现在pip版本号中，复现环境时必须一并记录。
- 基础模型目录：`/data/models/cogvlm-base-490/`；分词器目录：`/data/models/vicuna-7b-v1.5/`。
- 成功检查点：`/data/coding/MapReader/checkpoints/day17-short/finetune-cogvlm-base-490-11-26-22-44/10/mp_rank_00_model_states.pt`。这是增量权重，需与原始基础模型配合加载，且不含完整优化器状态；CPU读回及两类张量存在性检查已通过，尚未验证整体恢复后的逐参数匹配与推理。
- 成功训练日志：`/data/coding/MapReader/runs/day17/train10_retry2.log`。运行脚本为 `finetune_demo/finetune_10steps.sh`，配置为 `finetune_demo/test_config_bf16_single.json`，序列长度1536。单步日志为 `runs/day17/one_step_fulltext.log`，均位于云端项目目录下。
- 以上训练代码和SAT补丁目前保存在云端，尚未同步回本地MapReader仓库或提交GitHub。10步仅验证训练与保存流程，未开展独立评测，不用不同样本或不同截断长度的loss直接判断效果。
- 今日收尾待平台确认：编辑器保存全部文件；释放实例时选择“保存数据”，保留整个 `/data`，建议命名 `day17-MapReader-trained`。这会保留基础模型、增量权重、代码、日志、分词器及Python环境；GPU停止计费和数据保存完成状态需在平台核对。

## 明日计划

- 恢复 `day17-MapReader-trained` 保存的数据，检查基础模型、增量检查点及SAT保存补丁；导出完整依赖清单，将已验证的云端代码与运行配置同步到本地项目。
- 重建基础模型与相同LoRA结构，加载增量权重；核验所有可训练参数的名称、形状及加载后的数值，确认未遗漏视觉层参数。
- 对一张地图生成描述，保存原始输出，再与基础模型输出及人工参考描述核查；训练样本上的输出仅用于功能验证。
- 推进正式实验前，确定训练/验证划分、固定生成设置和评测方式，并单独解决严格断点续训所需的优化器状态保存。
