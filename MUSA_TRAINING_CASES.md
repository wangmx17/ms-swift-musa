# MUSA 非量化训练示例

按训练方法选择入口。下表的卡数是示例使用的配置，不是最低显存或卡数要求。点击脚本名可查看完整参数；从仓库根目录执行，例如在一张空闲卡上运行 NEFTune：

```bash
MUSA_VISIBLE_DEVICES=0 bash examples/train/tuners/neftune/train_musa.sh
```

`train_musa.sh` 设置设备和运行环境，微调参数在它调用的 [train.sh](examples/train/tuners/neftune/train.sh) 中。其他包装脚本也沿用同目录的训练配置。

**验证范围（2026-12-16）**：记录 MTT S5000 上实际运行过的训练配方。上游示例参考 [ms-swift 4.7.0.dev0](https://github.com/modelscope/ms-swift/tree/d5253cbc5fe3258f143d1826d4078471fa0fc5dc/examples)，项目目标版本为 Transformers 5.12.1。历史验证使用过不同版本，包含 Training Suite 2.2.0、Transformers 5.16.1 和 datasets 4.8.4；不能据此推断所有组合均已在 5.12.1 复测。步数来自训练记录，部分 MUSA 入口在训练后整理，未逐个重新跑整模。这里只说明训练功能，不承诺收敛、CUDA 数值等价或任意组合续训。

## 基础训练与微调

### Qwen3.5-4B：全参数与 LoRA

| 方法 | 默认卡数 | 入口 | 已验证范围 |
|---|---:|---|---|
| 全参数 CPT / SFT | 4 | [qwen3_5_4b_full.sh](examples/models/qwen3_5/qwen3_5_4b_full.sh) | ZeRO-3，CPT、SFT 各 100 步 |
| LoRA CPT / SFT | 1 | [qwen3_5_4b_lora.sh](examples/models/qwen3_5/qwen3_5_4b_lora.sh) | CPT、SFT 各 100 步；脚本按可见卡数启动进程 |

先核对 [依赖](requirements/qwen35_musa.txt)、模型与数据路径。第一个参数传 `cpt` 或 `sft`，第二个参数传输入模型目录。省略阶段会执行 `all`，还包含 DPO。用 `QWEN35_DATA_DIR` 指定数据目录，`QWEN35_RUN_DIR` 指定尚不存在的输出目录；启动前检查脚本内的缓存路径。LoRA 脚本在各阶段训练后还会合并权重。

### Qwen2.5-7B-Instruct：单卡微调与训练策略

以下十项对应配方均完成 **63/63 步**。AdaLoRA 至 OLoRA 的六个入口启用 `training-musa-adaptor`，运行前确认已经安装；LISA、NEFTune、LLaMAPro 和 GaLore 关闭其自动加载，使用 torchada。不要把其中一组的环境设置直接套到另一组。

| 方法 | 训练时的变化 | 关键参数 | MUSA 入口 |
|---|---|---|---|
| AdaLoRA | 动态分配低秩预算 | `--tuner_type adalora` | [adalora](examples/train/tuners/adalora/train_musa.sh) |
| Adapter | 训练插入的适配模块 | `--tuner_type adapter` | [adapter](examples/train/tuners/adapter/train_musa.sh) |
| BOFT | 分块正交变换 | `--tuner_type boft` | [boft](examples/train/tuners/boft/train_musa.sh) |
| DoRA | 分解权重幅值与方向 | `--use_dora true` | [dora](examples/train/tuners/dora/train_musa.sh) |
| PiSSA | 使用主奇异分量初始化 | `--init_weights pissa` | [pissa](examples/train/tuners/pissa/train_musa.sh) |
| OLoRA | 使用正交分解初始化 | `--init_weights olora` | [olora](examples/train/tuners/olora/train_musa.sh) |
| LISA | 动态选择参与训练的层 | `--lisa_activated_layers 2` | [lisa](examples/train/tuners/lisa/train_musa.sh) |
| NEFTune | LoRA 训练时向输入词向量加入噪声 | `--neftune_noise_alpha 15` | [neftune](examples/train/tuners/neftune/train_musa.sh) |
| LLaMAPro | 扩展并训练新增的模型层 | `--llamapro_num_new_blocks 4` | [llamapro](examples/train/tuners/llamapro/train_musa.sh) |
| GaLore | 全参数训练时投影梯度 | `--use_galore true` | [galore](examples/train/tuners/galore/train_galore_musa.sh) |

## 分布式训练

除特别注明外，模型为 Qwen2.5-7B-Instruct。TP、SP、PP、EP 分别表示张量、序列、流水线和专家并行。标为「原脚本」的入口保留 CUDA 示例写法，需在已配置 torch_musa 和 torchada 的环境中使用，实测使用 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=0` 和 `TORCHADA_FORCE_CUDA_AVAILABLE=1`，并通过 `MUSA_VISIBLE_DEVICES` 选择对应数量的卡。

| 后端 / 方案 | 卡数 | 脚本 | 训练记录与限制 |
|---|---:|---|---|
| Transformers · DDP LoRA | 2 | [原脚本](examples/train/multi-gpu/ddp/train.sh) | 63/63，两个进程各用一张卡 |
| Transformers · DDP + device_map | 4 | [原脚本](examples/train/multi-gpu/ddp_device_map/train.sh) | 两个进程各跨两卡。Transformers 5.12.1 原版 63/63；5.16.1 有 `no_placement_params` 接口冲突 |
| Transformers · FSDP2 LoRA | 2 | [train_musa.sh](examples/train/multi-gpu/fsdp2_lora/train_musa.sh) | 63/63，Accelerate 使用 [FULL_STATE_DICT 配置](examples/train/multi-gpu/fsdp2_lora/fsdp2.json) |
| DeepSpeed · ZeRO-2 LoRA | 2 | [train_zero2_musa.sh](examples/train/multi-gpu/deepspeed/train_zero2_musa.sh) | 63/63，分片优化器状态和梯度 |
| DeepSpeed · ZeRO-3 LoRA | 2 | [train_zero3_musa.sh](examples/train/multi-gpu/deepspeed/train_zero3_musa.sh) | 63/63，进一步分片模型参数 |
| Ray + ZeRO-3 LoRA | 4 | [sft_musa.sh](examples/train/multi-node/ray/sft_musa.sh) | 160/160，实测为单机四卡，见 [Ray 配置](examples/train/multi-node/ray/sft.yaml) |
| Transformers · Qwen3.5-4B 长文本 LoRA | 8 | [sequence_parallel_qwen3_5_musa.sh](examples/train/sequence_parallel/sequence_parallel_qwen3_5_musa.sh) | SP4、padding-free，308/1125 步后主动停止，已保存权重 |
| Megatron · Dense LoRA | 2 | [dense_musa.sh](examples/megatron/lora/dense_musa.sh) | TP2 + SP，93/93；需要 Megatron-MUSA 和 Megatron-LM |

**特定集群示例**：[Qwen3.5-122B-A10B 四机 LoRA SFT](docs/source/BestPractices/Qwen3_5_122B_A10B_MUSA_LoRA.md) 使用 4 × 8 卡、EP8，完成 20 步和 adapter 保存。依赖指定主机、共享目录和专用环境，迁移前请查阅该指南。

## 训练配方已验证，MUSA 入口待合入

下列链接指向入口 PR。训练记录对应原配方，分支中的新入口需单独查看验证说明。

| 模型 | 训练方案 | 卡数 | 实测结果 | 入口 PR |
|---|---|---:|---|---|
| Qwen2.5-7B-Instruct | Transformers LoRA SFT | 1 | 94/94；另从 checkpoint-50 续训至 94 | [#45](https://github.com/wangmx17/ms-swift-musa/pull/45) |
| Qwen3.5-35B-A3B | Megatron MoE LoRA · EP4 | 4 | 217/217 | [#44](https://github.com/wangmx17/ms-swift-musa/pull/44) |
| Qwen2.5-7B | Megatron 32K SFT · TP4 + SP | 4 | 1000/1000，验证 loss 逐次上升，仅确认训练流程 | [#57](https://github.com/wangmx17/ms-swift-musa/pull/57) |
| Qwen2.5-7B | Megatron 流式 CPT · TP4 + SP | 4 | 2137/10000 步后主动停止，已完成 4 次保存 | [#58](https://github.com/wangmx17/ms-swift-musa/pull/58) |
| Qwen1.5-MoE-A2.7B | Megatron MoE SFT · PP2 + EP4 | 8 | 1216/1216，实际 TP1、未启用 SP | [#59](https://github.com/wangmx17/ms-swift-musa/pull/59) |

## 依赖修复或暂不支持

| 训练方案 | 使用边界 |
|---|---|
| [ReFT](examples/train/tuners/reft/train.sh) | Qwen2.5-7B-Instruct 单卡，依赖架构名和旋转矩阵修复。候选修复在 Transformers 5.12.1 上完成 63/63，见 [#54](https://github.com/wangmx17/ms-swift-musa/pull/54)。原版不通过。 |
| Qwen3.5-35B-A3B 图文 LoRA | Transformers 四卡 ZeRO-3，手写公式识别（LaTeX OCR）。[MUSA 入口（#62）](https://github.com/wangmx17/ms-swift-musa/blob/a4ed0101e768eb46976a0c14cf96148c9a5eb9f7/examples/models/qwen3_5/transformers_qwen3_5_35b_a3b_lora_zero3_musa.sh)，对照[原脚本](examples/models/qwen3_5/transformers.sh)。`grouped_mm` 需要包含 `histc` 同步修复（torch_musa `d185d57d` 或等效修复）的构建。124/124 步实测通过插件接入修复版算子，新入口不加载该插件。与 Megatron EP4（#44）不同。 |
| Bone、LoRA-GA | 暂不支持。MiSS 训练记录不能作为原生 Bone 的验证；LoRA-GA 原始依赖与数据集接口不兼容。 |
| Unsloth、LongLoRA | 暂不支持。Transformers 5.12.1 原始配方分别遇到[标签形状断言](https://github.com/wangmx17/ms-swift-musa/pull/55#issuecomment-7763845999)和[注意力接口不兼容](https://github.com/wangmx17/ms-swift-musa/pull/56#issuecomment-7763847933)。 |

## 维护约定

新增或变更训练支持时，在同一 PR 更新本表的模型、方法、卡数、入口、实测范围及版本限制。已有配方直接更新原行，入口合入时将 PR 链接换成仓库内脚本链接。单项参数检查、故障探针和恢复续训记录随原配方维护，不单独计为训练方法。
