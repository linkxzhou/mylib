# LLM From 0 - 从零构建小型中文大语言模型

## 项目简介

本项目旨在从零构建一个约 **100M 参数** 的中文小型 Decoder-only 语言模型，遵循 `llm_from0/` 公共包的设计理念：

- **模块化**：每个组件独立，便于调试和替换
- **可复现**：固定随机种子、明确的数据流、确定性评估
- **轻量高效**：优先在 Apple MPS (M芯片) 上训练和推理

## 技术路线

1. **纯文本 Base LLM** (60M-100M 参数)
   - Decoder-only 架构（GQA、KV Cache、Flash Attention）
   - 支持 LoRA 微调
   - 支持指令微调（SFT / Chat LLM）

2. **VLM 扩展** (80M-150M 总参数)
   - 视觉编码器：CLIP / SigLIP / SigLIP2
   - 视觉投影器：Linear / LayerNorm+Linear / MLP
   - 冻结策略：只训练 projector，冻结视觉编码器和 LLM

## 目录结构

```
from0-buildllm/
├── 1-train_tokenizer.py ... 29-export-vlm.py    # 29个入口脚本
├── llm_from0/                                    # 公共包
│   ├── __init__.py
│   ├── attention.py
│   ├── config.py
│   ├── dpo.py
│   ├── lora.py
│   ├── model_config.py
│   ├── moe.py
│   ├── position_encoding.py
│   ├── pretrain_data.py
│   ├── sft_data.py
│   ├── tokenizer.py
│   ├── trainer.py
│   ├── transformer.py
│   ├── utils.py
│   ├── vision_encoder.py
│   ├── vision_projector.py
│   └── vlm_model.py
├── plan.md                                       # 本文件：重构计划
├── readme.md                                     # 快速开始指南
└── requirements.txt                              # Python 依赖
```

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 训练 Tokenizer

```bash
python 1-train_tokenizer.py --profile tiny
```

### 预训练 LLM

```bash
python 3-pretrain.py --profile tiny
```

### SFT (监督微调)

```bash
python 5-myfull_sft.py --profile tiny
```

### DPO / 偏好对齐

```bash
python 7-mydpo_sft.py --profile tiny
```

### LoRA 微调

```bash
python 8-mylora_sft.py --profile tiny
```

### 启动 API 服务

```bash
python 28-api-server.py --model_dir checkpoints/sft_final --host 0.0.0.0 --port 8000
```

### 导出 VLM

```bash
python 29-export-vlm.py --model_dir checkpoints/sft_final --output_dir models/llm_export
```

## 29 个入口脚本

| 编号 | 脚本名 | 主要功能 |
|------|--------|----------|
| 1 | `1-train_tokenizer.py` | BPE Tokenizer 训练 |
| 2 | `2-data_preprocessing.py` | 预训练数据处理 |
| 3 | `3-tokenizer.py` | Tokenizer 训练 |
| 4 | `4-model-config.py` | 配置与参数量估算 |
| 5 | `5-position-encoding.py` | RoPE 与位置编码实验 |
| 6 | `6-attention.py` | 注意力机制实验 |
| 7 | `7-moe.py` | 小型 MoE 可选实验 |
| 8 | `8-transformer.py` | Transformer 主体 |
| 9 | `9-pretrain-data.py` | 预训练语料入库 |
| 10 | `10-pretrain.py` | LLM 正式预训练 |
| 11 | `11-sft-data.py` | SFT 数据加载与处理 |
| 12 | `12-full-sft.py` | 全参数 SFT |
| 13 | `13-lora-sft.py` | LoRA SFT / QLoRA |
| 14 | `14-dpo.py` | DPO 偏好对齐 |
| 15 | `15-eval.py` | 评估与生成 |
| 16 | `16-infer.py` | 命令行推理 |
| 17 | `17-chat-ui.py` | Gradio 聊天 UI |
| 18 | `18-export-llm.py` | LLM 导出 |
| 19 | `19-vision-encoder.py` | 视觉编码器 |
| 20 | `20-image-processor.py` | 图像预处理 |
| 21 | `21-vlm-config.py` | VLM 配置 |
| 22 | `22-vision-projector.py` | 视觉投影器 |
| 23 | `23-vlm-model.py` | VLM 主模型 |
| 24 | `24-vlm-data.py` | 图文数据 |
| 25 | `25-vlm-pretrain.py` | VLM 预训练 |
| 26 | `26-vlm-sft.py` | VLM SFT |
| 27 | `27-vlm-eval-infer.py` | VLM 评估与推理 |
| 28 | `28-api-server.py` | API 服务 |
| 29 | `29-export-vlm.py` | VLM 导出 |

## 设计原则

1. **脚本编号即学习路线**：从 LLM 基础组件开始，最后扩展到 VLM。
2. **先纯文本，后多模态**：先得到可用的 100M 以内 LLM，再接入视觉。
3. **小模型优先**：默认配置服务于 100M 左右训练和推理。
4. **公共包承载可复用逻辑**：编号文件作为脚本入口，真实实现放入 `llm_from0/`。
5. **多模态轻量化**：冻结视觉编码器，优先训练 projector；必要时使用 LoRA。
6. **兼容 HuggingFace**：导出时尽量支持 `transformers` 风格目录和配置。

## 推荐运行顺序

```bash
python 3-tokenizer.py
python 9-pretrain-data.py
python 11-sft-data.py
python 15-eval.py
python 16-infer.py
```

## 风险与注意事项

1. **文件名 import 问题**：编号脚本不能直接 import，必须依赖 `llm_from0/` 公共包。
2. **参数量控制**：视觉编码器如果使用 base 级别，冻结也会计入总参数；若严格 100M，需要选 tiny/small vision encoder 或接受总参数略超。
3. **image token 数量**：小 LLM 对长视觉 token 很敏感，建议先用 64-128 个 image tokens。
4. **数据质量优先**：小 VLM 比大模型更依赖干净数据，caption/VQA 数据要先小规模人工检查。
5. **合成数据风险**：强模型生成数据可能包含幻觉、模板化、偏见和重复模式，必须过滤、抽检并混入真实数据。
6. **先跑通再扩大**：先用几百/几千条图文样本验证 loss 下降和推理闭环，再扩大数据量。
7. **避免一次性全参训练**：VLM 阶段默认冻结 vision encoder 和 LLM，只训练 projector。

## 建议目录结构

```text
from0-buildllm/
├── 1-config.py          # 全局配置、日志、设备检测
├── 2-utils.py           # 通用工具
├── 3-tokenizer.py       # BPE/SentencePiece tokenizer
├── 4-model-config.py    # 配置与参数估算
├── 5-position-encoding.py  # 位置编码实验
├── 6-attention.py       # 注意力实验
├── 7-moe.py             # MoE 实验
├── 8-transformer.py     # Transformer 主体
├── 9-pretrain-data.py   # 预训练数据入口
├── 10-pretrain.py       # LLM 预训练
├── 11-sft-data.py       # SFT 数据
├── 12-full-sft.py       # 全参数 SFT
├── 13-lora-sft.py       # LoRA SFT
├── 14-dpo.py            # DPO 偏好对齐
├── 15-eval.py           # 评估脚本
├── 16-infer.py          # 推理
├── 17-chat-ui.py        # 聊天 UI
├── 18-export-llm.py     # LLM 导出
├── 19-vision-encoder.py # 视觉编码器
├── 20-image-processor.py # 图像预处理
├── 21-vlm-config.py     # VLM 配置
├── 22-vision-projector.py # 视觉投影器
├── 23-vlm-model.py      # VLM 主模型
├── 24-vlm-data.py       # 图文数据
├── 25-vlm-pretrain.py   # VLM 预训练
├── 26-vlm-sft.py        # VLM SFT
├── 27-vlm-eval-infer.py # 评估与推理
├── 28-api-server.py     # API 服务
└── 29-export-vlm.py     # VLM 导出
```

**注意**：`11-mcpserver.py` 因文件名含 `-`，不能被普通 Python import 导入，故仅作命令行入口，实际功能由 `llm_from0/` 包提供。

## 建议依赖关系

```mermaid
graph TD
    A[1-config.py] --> B[2-utils.py]
    A --> C[3-tokenizer.py]
    B --> D[4-model-config.py]
    C --> E[5-position-encoding.py]
    D --> F[6-attention.py]
    E --> G[7-moe.py]
    F --> H[8-transformer.py]
    H --> I[9-pretrain-data.py]
    I --> J[10-pretrain.py]

    J --> K[11-sft-data.py]
    J --> L[12-full-sft.py]
    J --> M[13-lora-sft.py]
    J --> N[14-dpo.py]

    K --> O[24-vlm-data.py]
    L --> O
    M --> O
    N --> P[15-eval.py]
    P --> Q[16-infer.py]
    Q --> R[17-chat-ui.py]
    R --> S[18-export-llm.py]
    S --> T[29-export-vlm.py]
```

## 关键验证点

1. **Tokenizer 训练** (`3-tokenizer.py`) 必须成功生成 `tokenizer.json` 等文件
2. **预训练数据** (`9-pretrain-data.py`) 必须能正确生成 `.bin` 文件
3. **LLM 预训练** (`10-pretrain.py`) 必须能跑通 tiny 配置且 loss 下降
4. **SFT 数据** (`11-sft-data.py`) 必须格式正确、label mask 正确
5. **DPO 偏好对齐** (`14-dpo.py`) 必须偏好 chosen 优于 rejected

## 部署与运维

1. **导出 VLM** (`29-export-vlm.py`) 应生成标准 HF 格式目录
2. **API 服务** (`28-api-server.py`) 应支持 `/health`、`/generate`、`/chat`、`/vision-chat`
3. **VLM 导出** 应包含：LLM 权重、tokenizer、projector 权重、配置文件
4. **部署建议**：
   - 使用 `uvicorn` 或 `gunicorn` 运行
   - 单进程即可，无需多进程或多线程
   - 显存不足时考虑量化（int8/int4）、ONNX、WebGPU
