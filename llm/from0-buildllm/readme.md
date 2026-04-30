# LLM From 0 — 从零构建中文小型 LLM / VLM

> 目标：在消费级硬件（Apple MPS / 单张 GPU）上，从零完整走完
> **Tokenizer 训练 → LLM 预训练 → 指令微调 → 偏好对齐 → 多模态扩展 → API 部署**
> 的全链路，最终得到约 **100M 参数**的中文小型 LLM 和 VLM。

---

## 目录

- [项目特点](#项目特点)
- [参数规模目标](#参数规模目标)
- [技术路线](#技术路线)
- [目录结构](#目录结构)
- [环境安装](#环境安装)
- [快速开始](#快速开始)
- [29 个入口脚本](#29-个入口脚本)
- [llm\_from0 公共包](#llm_from0-公共包)
- [推荐运行顺序](#推荐运行顺序)
- [配置档位](#配置档位)
- [数据规划](#数据规划)
- [合成数据参考](#合成数据参考)
- [显存与硬件建议](#显存与硬件建议)
- [风险与注意事项](#风险与注意事项)
- [设计原则](#设计原则)

---

## 项目特点

- **学习路径即编号**：29 个脚本按 `{idx}-{功能}.py` 严格编号，从基础组件到多模态逐步递进
- **公共包 + 入口脚本**：核心实现放入 `llm_from0/` 包，编号脚本只做命令行入口，避免 import 问题
- **smoke test 优先**：每个脚本都支持 `--smoke` 快速验证，29/29 通过后再切换真实数据
- **Apple MPS 友好**：默认适配 M 系列芯片，自动检测 `cuda / mps / cpu`
- **合成数据闭环**：内置数据规划、质量标准和合成流水线建议

---

## 参数规模目标

| 模型阶段 | 目标参数量 | 说明 |
| --- | ---: | --- |
| 纯文本 Base LLM | 60M–100M | 从零训练，单卡/MPS 可跑 |
| SFT / Chat LLM | 60M–100M | 在 Base LLM 上做指令微调和偏好对齐 |
| VLM 总参数 | 80M–150M | LLM + 视觉编码器 + projector，尽量控制在 100M |
| 可训练参数 | 1M–30M | 多模态阶段优先冻结视觉侧和 LLM，只训练 projector / LoRA |

---

## 技术路线

### 纯文本 LLM

- **架构**：Decoder-only Transformer，RMSNorm，SwiGLU MLP
- **注意力**：GQA（Grouped Query Attention）+ KV Cache + Flash Attention 自动适配
- **位置编码**：RoPE + NTK-aware scaling 接口
- **可选**：小型 MoE 专家层（`--enable_moe`）
- **微调**：全参数 SFT / LoRA / QLoRA / DPO

### 多模态 VLM

```
image → SigLIP/CLIP/SigLIP2 (冻结) → projector → image tokens
text  → tokenizer → text tokens
[image tokens + text tokens] → Decoder-only LLM → text output
```

- **视觉编码器**：CLIP / SigLIP / SigLIP2，优先使用 tiny/base 冻结版本
- **投影器**：Linear / LayerNorm+Linear / 2-layer MLP，可选 token 下采样
- **训练分阶段**：projector 预训练 → 视觉指令微调（冻结策略从轻到重）

---

## 目录结构

```
from0-buildllm/
├── 1-config.py              # 全局配置、设备检测、默认超参
├── 2-utils.py               # 数据读写、文本清洗、去重工具
├── 3-tokenizer.py           # BPE Tokenizer 训练（HF 兼容）
├── 4-model-config.py        # LLM/VLM 配置类、参数量估算
├── 5-position-encoding.py   # RoPE 实验与可视化
├── 6-attention.py           # MHA/GQA、KV Cache、SDPA 适配
├── 7-moe.py                 # Tiny MoE 可选实验
├── 8-transformer.py         # Decoder-only LLM 主体
├── 9-pretrain-data.py       # 预训练数据处理，输出 .bin
├── 10-pretrain.py           # LLM 预训练（梯度累积、AMP、断点）
├── 11-sft-data.py           # 指令数据处理，chat template + label mask
├── 12-full-sft.py           # 全参数 SFT
├── 13-lora-sft.py           # LoRA / QLoRA 微调
├── 14-dpo.py                # DPO 偏好对齐
├── 15-eval.py               # PPL、loss、固定问答集评估
├── 16-infer.py              # 命令行推理（流式、KV Cache）
├── 17-chat-ui.py            # Gradio 文本聊天 UI
├── 18-export-llm.py         # LLM 导出（HF 格式、fp16/bf16）
├── 19-vision-encoder.py     # 视觉编码器加载与封装
├── 20-image-processor.py    # 图片读取、resize、normalize
├── 21-vlm-config.py         # VLM 配置、special token、冻结策略
├── 22-vision-projector.py   # Linear/MLP projector
├── 23-vlm-model.py          # VLM 主模型（image + text → text）
├── 24-vlm-data.py           # 图文 caption/VQA/SFT 数据
├── 25-vlm-pretrain.py       # Projector 图文对齐预训练
├── 26-vlm-sft.py            # 视觉指令微调
├── 27-vlm-eval-infer.py     # VLM 评估与单图问答推理
├── 28-api-server.py         # FastAPI HTTP 服务（文本+图文）
├── 29-export-vlm.py         # VLM 导出（HF/ONNX/量化准备）
│
├── llm_from0/               # 公共包（核心实现）
│   ├── __init__.py
│   ├── attention.py         # GQA、KV Cache、Flash Attention
│   ├── config.py            # 日志、设备、路径配置
│   ├── dpo.py               # DPO/ORPO 损失
│   ├── lora.py              # LoRA 注入与合并
│   ├── model_config.py      # LLMConfig / VLMConfig 数据类
│   ├── moe.py               # MoE 专家层
│   ├── position_encoding.py # RoPE 预计算与应用
│   ├── pretrain_data.py     # 预训练数据集
│   ├── sft_data.py          # SFT 数据集与 label mask
│   ├── tokenizer.py         # Tokenizer 封装
│   ├── trainer.py           # 通用训练循环（梯度累积、AMP、cosine lr）
│   ├── transformer.py       # TransformerBlock、Decoder LLM、generate()
│   ├── utils.py             # set_seed、safe_mkdir、json_dump 等
│   ├── vision_encoder.py    # CLIP/SigLIP 封装
│   ├── vision_projector.py  # Linear/MLP projector
│   └── vlm_model.py         # VLM 主模型（含多模态 forward）
│
├── datasets/                # 原始语料与图文数据
├── checkpoints/             # 训练中间产物
├── models/                  # 最终导出模型
├── outputs/                 # 评估报告、配置快照
├── logs/                    # 训练日志
├── plan.md                  # 详细重构计划（29 步）
├── verify_all.sh            # 全量 smoke test（29/29 通过）
└── requirements.txt         # Python 依赖
```

---

## 环境安装

**Python 3.9+，推荐 3.10 或 3.11。**

```bash
pip install -r requirements.txt
```

核心依赖说明：

| 包 | 用途 |
| --- | --- |
| `torch>=2.0` | 训练与推理核心（MPS/CUDA/CPU） |
| `transformers>=4.35` | Tokenizer 兼容、视觉编码器加载 |
| `tokenizers>=0.15` | BPE 训练 |
| `safetensors>=0.4` | 高效权重保存（解决共享 tensor 问题） |
| `Pillow`, `torchvision` | 图像处理（VLM 阶段） |
| `fastapi`, `uvicorn` | API 服务（可选） |
| `gradio>=4.0` | Web 聊天 UI（可选） |
| `pandas`, `pyarrow` | parquet 数据格式（可选） |

---

## 快速开始

### 验证所有脚本可运行（smoke test）

```bash
bash verify_all.sh
# 预期输出：29/29 PASSED
```

### 训练 Tokenizer

```bash
python 3-tokenizer.py --profile tiny --smoke
```

### 预处理预训练数据

```bash
python 9-pretrain-data.py --profile tiny --smoke
```

### 预训练 LLM

```bash
python 10-pretrain.py --profile tiny --smoke
# 或正式训练（需要真实数据）：
# accelerate launch --num_processes=1 10-pretrain.py --profile small-100m
```

### 全参数 SFT

```bash
python 12-full-sft.py --profile tiny --smoke
```

### LoRA 微调

```bash
python 13-lora-sft.py --profile tiny --smoke
```

### DPO 偏好对齐

```bash
python 14-dpo.py --profile tiny --smoke
```

### 命令行推理

```bash
python 16-infer.py --model_dir checkpoints/sft_final --interactive
```

### 启动聊天 UI

```bash
python 17-chat-ui.py --model_dir checkpoints/sft_final
# 浏览器访问 http://localhost:7860
```

### 启动 API 服务

```bash
python 28-api-server.py --model_dir checkpoints/sft_final --port 8000
# 测试：curl http://localhost:8000/health
```

### 导出 LLM（HF 格式）

```bash
python 18-export-llm.py --model_dir checkpoints/sft_final --output_dir models/llm_export
```

### 多模态推理

```bash
python 27-vlm-eval-infer.py \
  --model_dir models/vlm_export \
  --image path/to/image.jpg \
  --prompt "描述这张图片"
```

### 导出 VLM

```bash
python 29-export-vlm.py --model_dir checkpoints/vlm_sft --output_dir models/vlm_export
```

---

## 29 个入口脚本

### LLM 阶段（1–18）

| 编号 | 脚本 | 功能 | 核心模块 |
| ---: | --- | --- | --- |
| 1 | `1-config.py` | 全局配置、路径、设备检测 | `llm_from0/config.py` |
| 2 | `2-utils.py` | 文本清洗、去重、bin 读写工具 | `llm_from0/utils.py` |
| 3 | `3-tokenizer.py` | 从零训练 BPE Tokenizer（HF 兼容） | `llm_from0/tokenizer.py` |
| 4 | `4-model-config.py` | LLMConfig/VLMConfig、参数量估算 | `llm_from0/model_config.py` |
| 5 | `5-position-encoding.py` | RoPE、NTK-aware scaling 实验 | `llm_from0/position_encoding.py` |
| 6 | `6-attention.py` | GQA、KV Cache、Flash Attention | `llm_from0/attention.py` |
| 7 | `7-moe.py` | Top-k gate MoE 可选实验 | `llm_from0/moe.py` |
| 8 | `8-transformer.py` | Decoder-only LLM 主体、generate() | `llm_from0/transformer.py` |
| 9 | `9-pretrain-data.py` | 预训练语料 tokenize → `.bin` | `llm_from0/pretrain_data.py` |
| 10 | `10-pretrain.py` | LLM 预训练（梯度累积、AMP、cosine lr） | `llm_from0/trainer.py` |
| 11 | `11-sft-data.py` | 指令数据处理、chat template、label mask | `llm_from0/sft_data.py` |
| 12 | `12-full-sft.py` | 全参数 SFT | `llm_from0/trainer.py` |
| 13 | `13-lora-sft.py` | LoRA / QLoRA 微调 | `llm_from0/lora.py` |
| 14 | `14-dpo.py` | DPO / ORPO 偏好对齐 | `llm_from0/dpo.py` |
| 15 | `15-eval.py` | PPL、loss、固定问答集评估 | `llm_from0/transformer.py` |
| 16 | `16-infer.py` | 命令行推理（流式、top-p/k、KV Cache） | `llm_from0/transformer.py` |
| 17 | `17-chat-ui.py` | Gradio 文本聊天 UI | `llm_from0/transformer.py` |
| 18 | `18-export-llm.py` | 导出 HF 格式目录、fp16/bf16 转换 | `llm_from0/transformer.py` |

### VLM 阶段（19–29）

| 编号 | 脚本 | 功能 | 核心模块 |
| ---: | --- | --- | --- |
| 19 | `19-vision-encoder.py` | 加载/封装 CLIP/SigLIP 视觉编码器 | `llm_from0/vision_encoder.py` |
| 20 | `20-image-processor.py` | 图片读取、resize、normalize、batch collate | `llm_from0/vision_encoder.py` |
| 21 | `21-vlm-config.py` | VLM 配置、special token、冻结策略、参数分布 | `llm_from0/model_config.py` |
| 22 | `22-vision-projector.py` | Linear/MLP projector，视觉→LLM 空间映射 | `llm_from0/vision_projector.py` |
| 23 | `23-vlm-model.py` | VLM 主模型，image+text forward 和 generate | `llm_from0/vlm_model.py` |
| 24 | `24-vlm-data.py` | 图文 caption/VQA/SFT 数据，parquet/jsonl | `llm_from0/vlm_model.py` |
| 25 | `25-vlm-pretrain.py` | 冻结 LLM+视觉，只训练 projector 对齐 | `llm_from0/trainer.py` |
| 26 | `26-vlm-sft.py` | 视觉指令微调（caption、VQA、OCR） | `llm_from0/trainer.py` |
| 27 | `27-vlm-eval-infer.py` | VLM 评估、单图问答、图片描述 | `llm_from0/vlm_model.py` |
| 28 | `28-api-server.py` | FastAPI 服务（`/health /generate /chat /vision-chat`） | `llm_from0/vlm_model.py` |
| 29 | `29-export-vlm.py` | VLM 导出（HF/ONNX/量化准备，含 model_card） | `llm_from0/vlm_model.py` |

---

## llm_from0 公共包

> 所有核心实现都在此包中，编号脚本只做命令行入口（文件名含 `-` 无法直接 import）。

| 模块 | 内容 |
| --- | --- |
| `config.py` | 日志、设备检测、路径、配置快照 |
| `utils.py` | `set_seed`, `safe_mkdir`, `json_dump`, `.bin` 读写 |
| `tokenizer.py` | BPE 训练封装、HF 兼容加载 |
| `model_config.py` | `LLMConfig`, `VLMConfig`，参数量估算 |
| `position_encoding.py` | RoPE 预计算、NTK-aware scaling |
| `attention.py` | GQA 注意力，KV Cache，SDPA/Flash Attention 适配 |
| `moe.py` | Top-1/2 gate，负载均衡 loss |
| `transformer.py` | RMSNorm, SwiGLU, Block, Decoder LLM, `generate()` |
| `pretrain_data.py` | 预训练 `.bin` Dataset |
| `sft_data.py` | chat template, label mask Dataset |
| `trainer.py` | 训练循环，梯度累积，AMP，cosine lr，断点恢复 |
| `lora.py` | LoRA 注入，adapter 保存，weight merge |
| `dpo.py` | DPO / ORPO 损失函数 |
| `vision_encoder.py` | CLIP / SigLIP 封装，冻结，图片预处理 |
| `vision_projector.py` | Linear / MLP projector，token 下采样 |
| `vlm_model.py` | VLM forward，image token 替换，多模态 generate |

---

## 推荐运行顺序

### 阶段一：纯文本 LLM

```bash
# 1. 训练 Tokenizer
python 3-tokenizer.py --profile small-100m

# 2. 预处理预训练数据
python 9-pretrain-data.py --profile small-100m

# 3. LLM 预训练
accelerate launch --num_processes=1 10-pretrain.py --profile small-100m

# 4. 处理 SFT 数据
python 11-sft-data.py --profile small-100m

# 5. 全参数 SFT（或 LoRA）
python 12-full-sft.py --profile small-100m
# python 13-lora-sft.py --profile small-100m

# 6. DPO 偏好对齐
python 14-dpo.py --profile small-100m

# 7. 评估与推理验证
python 15-eval.py --model_dir checkpoints/sft_final
python 16-infer.py --model_dir checkpoints/sft_final --interactive

# 8. 导出
python 18-export-llm.py --model_dir checkpoints/sft_final --output_dir models/llm_export
```

### 阶段二：多模态 VLM

```bash
# 9. 验证视觉编码器
python 19-vision-encoder.py --smoke
python 20-image-processor.py --smoke

# 10. Projector 预训练（图文空间对齐）
python 25-vlm-pretrain.py --freeze_llm 1 --freeze_vision 1 --profile small-100m

# 11. 视觉指令微调
python 26-vlm-sft.py --freeze_vision 1 --train_projector 1 --profile small-100m

# 12. 评估与推理
python 27-vlm-eval-infer.py --model_dir checkpoints/vlm_sft --image path/to/image.jpg

# 13. 启动 API
python 28-api-server.py --model_dir models/vlm_export --port 8000

# 14. 导出 VLM
python 29-export-vlm.py --model_dir checkpoints/vlm_sft --output_dir models/vlm_export
```

---

## 配置档位

每个脚本通过 `--profile` 参数切换配置档位：

| 档位 | 用途 | hidden | layers | heads（kv） | 词表 | seq_len |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tiny` | smoke test，秒级验证 | 64 | 2 | 4 (2) | 1000 | 128 |
| `small-60m` | 快速实验 | 512 | 8 | 8 (4) | 16000 | 1024 |
| `small-100m` | 主训练目标 | 768 | 12 | 12 (6) | 32000 | 2048 |

> 所有开发流程都应先用 `--profile tiny --smoke` 跑通，再切换 `small-100m`。

---

## 数据规划

### 推荐数据量

| 阶段 | 首轮规模 | 扩展规模 |
| --- | ---: | ---: |
| Tokenizer 语料 | 50MB–500MB | 1GB+ |
| LLM 预训练 | 10M–100M tokens | 0.5B–2B tokens |
| 合成 textbook 数据 | 1k–10k 条 | 100k–1M 条 |
| SFT 数据 | 1k–10k 条 | 50k–200k 条 |
| DPO/ORPO 偏好对 | 1k–5k 对 | 10k–50k 对 |
| VLM caption | 5k–50k 图 | 100k+ 图 |
| VLM SFT/VQA | 5k–20k 条 | 100k–500k 条 |

### 数据格式

**预训练**：纯文本，tokenize 后保存为 `train.bin` / `valid.bin`（uint16/uint32 token id 序列）

**SFT**：JSONL 格式，每行一个 `messages` 列表：

```jsonl
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

**DPO**：每行含 `prompt / chosen / rejected`：

```jsonl
{"prompt": "...", "chosen": "...", "rejected": "..."}
```

**VLM 图文**：JSONL 或 parquet，每条含 `image_path / messages`：

```jsonl
{"image_path": "data/images/001.jpg", "messages": [{"role": "user", "content": "<image>\n描述这张图片"}, {"role": "assistant", "content": "图片中..."}]}
```

---

## 合成数据参考

| 论文/项目 | 核心思想 | 对本项目的启发 |
| --- | --- | --- |
| TinyStories (`arXiv:2305.07759`) | GPT 生成儿童故事，小模型也能流畅语言 | 合成短、干净的中文故事/科普预训练数据 |
| phi-1 (`arXiv:2306.11644`) | textbook-quality 数据训练小模型 | 合成"教材式"中文知识、代码、数学解释 |
| Self-Instruct (`arXiv:2212.10560`) | 模型自举生成指令数据 | 批量生成中文 SFT，做去重和质量过滤 |
| WizardLM / Evol-Instruct (`arXiv:2304.12244`) | 简单指令逐步改写为复杂指令 | 从简单任务演化出多约束、多步骤中文指令 |
| Orca (`arXiv:2306.02707`) | 小模型学习 GPT-4 推理轨迹 | 合成带 reasoning trace 的数学、逻辑问答 |
| LIMA (`arXiv:2305.11206`) | 少量高质量 SFT 数据效果显著 | 精选 1k–10k 条高质量样本做早期 SFT |
| LLaVA (`arXiv:2304.08485`) | GPT-4 生成多模态视觉指令数据 | 为图片生成多轮视觉问答和指令跟随样本 |
| ALLaVA (`arXiv:2402.11684`) | GPT-4V 合成细粒度标注，训练轻量 VLM | 多模态阶段优先构建高质量合成 caption/VQA |

---

## 显存与硬件建议

| 硬件 | 推荐配置 | 备注 |
| --- | --- | --- |
| Apple M 芯片（统一内存 ≥16GB） | `--profile small-100m`，bf16，batch=4，grad_accum=8 | 自动使用 MPS 设备 |
| 单卡 GPU 8GB（RTX 3060/4060） | `--profile small-60m`，fp16，batch=4，gradient checkpointing | VRAM 不足时加 `--grad_ckpt` |
| 单卡 GPU 16GB+ | `--profile small-100m`，bf16，batch=8 | 推荐 |
| CPU only | `--profile tiny` smoke test only | 正式训练不推荐 |

**VLM 阶段额外显存**（视觉编码器）：

- SigLIP/CLIP ViT-Base：~340MB（冻结，不反传）
- SigLIP/CLIP ViT-Large：~1.2GB（建议改用 ViT-Base）

---

## 风险与注意事项

1. **文件名 import 问题**：编号脚本文件名含 `-`，不能被 Python `import`，核心逻辑必须放入 `llm_from0/` 包。

2. **先 smoke 再正式**：每新脚本先用 `--profile tiny --smoke` 跑通，确认无 bug 后再切正式数据。

3. **参数量控制**：CLIP ViT-Base 有 ~86M 参数（冻结状态也计入总量）；若严格控制在 100M，请选 tiny 视觉编码器或将 LLM 缩减到 60M。

4. **image token 数量**：小 LLM 对长视觉 token 敏感，建议先用 **64–128 个 image tokens**（patch_size=32 或启用 token 下采样）。

5. **label mask 必须正确**：SFT 和 VLM SFT 中只对 assistant 部分计算 loss，image token 区域也不应计算语言 loss。错误的 mask 会让模型学 user 输入。

6. **数据质量优先**：100M 小模型极依赖数据质量，合成数据必须过滤、抽检，并混入真实语料。

7. **合成数据风险**：强模型生成数据可能包含幻觉、模板化、偏见和重复模式，每批至少人工抽检 1%–5%。

8. **safetensors 共享 tensor**：若使用 `tie_word_embeddings`，保存前需对共享权重调用 `.clone()` 解除共享，否则 safetensors 报错。

9. **MPS 设备 LoRA**：在 Apple MPS 上，LoRA 注入后需显式将新参数迁移到 MPS 设备（已在 `llm_from0/lora.py` 中处理）。

10. **先跑通再扩大**：VLM 阶段先用几百张图片验证 loss 下降和推理闭环，再扩大数据量。

---

## 设计原则

1. **脚本编号即学习路线**：从基础组件到多模态，按顺序递进，每步独立可验证。
2. **先纯文本，后多模态**：先得到可用的文本 LLM，再接入视觉。
3. **公共包承载可复用逻辑**：编号脚本只做入口，实现放 `llm_from0/`。
4. **小模型优先**：默认配置面向 100M 以内，单卡/MPS 可跑。
5. **多模态轻量化**：冻结视觉编码器，优先训练 projector；必要时用 LoRA。
6. **HuggingFace 兼容**：Tokenizer 和导出格式尽量支持 `transformers` 标准接口。
7. **少而精的数据策略**：参考 LIMA / phi-1 思路，小模型优先追求数据质量而非数量。
