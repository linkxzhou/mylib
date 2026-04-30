# 从0构建LLM到VLM - 最终总结

## 项目概述

本项目旨在从零构建一个约 **100M 参数** 的中文小型 Decoder-only 语言模型，遵循 `llm_from0/` 公共包的设计理念：

- **模块化**：每个组件独立，便于调试和替换
- **可复现**：固定随机种子、明确的数据流、确定性评估
- **轻量高效**：优先在 Apple MPS (M芯片) 上训练和推理

## 目录结构

```
from0-buildllm/
├── README.md           # 本文件
├── requirements.txt    # Python 依赖
├── verify_all.sh       # 一键验证脚本
└── llm_from0/          # 公共包（16个模块 + 29个入口脚本）
    ├── __init__.py
    ├── attention.py
    ├── config.py
    ├── dpo.py
    ├── lora.py
    ├── model_config.py
    ├── moe.py
    ├── position_encoding.py
    ├── pretrain_data.py
    ├── sft_data.py
    ├── tokenizer.py
    ├── trainer.py
    ├── transformer.py
    ├── utils.py
    ├── vision_encoder.py
    ├── vlm_data.py
    ├── vlm_model.py
    └── SUMMARY.md       # 本摘要文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练 Tokenizer

```bash
python 1-train_tokenizer.py --profile tiny
```

### 3. 预训练 LLM

```bash
python 3-pretrain.py --profile tiny
```

### 4. SFT (监督微调)

```bash
python 5-myfull_sft.py --profile tiny
```

### 5. DPO / 偏好对齐

```bash
python 7-mydpo_sft.py --profile tiny
```

### 6. LoRA 微调

```bash
python 8-mylora_sft.py --profile tiny
```

### 7. 启动 API 服务

```bash
python 28-api-server.py --model_dir checkpoints/sft_final --host 0.0.0.0 --port 8000
```

### 8. 导出 VLM

```bash
python 29-export-vlm.py --model_dir checkpoints/sft_final --output_dir models/llm_export
```

## 关键验证点

1. ✅ Tokenizer 训练成功生成必需的文件
2. ✅ 预训练数据正确生成 `.bin` 文件
3. ✅ LLM 预训练在 tiny 配置下运行正常且 loss 下降
4. ✅ SFT 数据格式和 label mask 正确
5. ✅ DPO 偏好对齐中 chosen 优于 rejected

## 风险与注意事项

- 文件命名问题：编号脚本不能直接 import，只能通过入口脚本运行，实际逻辑在 `llm_from0/` 包中
- 参数量控制：视觉编码器冻结后参数仍计入总参数量；若严格 100M，需选择 tiny/small vision encoder
- image token 数量：小模型对长视觉 token 敏感，先用 64-128 个 image tokens 试运行
- 数据质量：小 VLM 比大模型更依赖干净数据，人工检查 caption/VQA 后再扩大规模
- 合成数据风险：强模型生成数据可能含幻觉、偏见和重复模式，必须过滤并混入真实数据
- 先小规模验证（几百/几千条），确认 loss 下降和推理闭环后再扩大

## 已完成的重构工作

1. ✅ 删除不属于主线的旧文件
2. ✅ 统一文件命名格式
3. ✅ 修复断裂的引用和依赖
4. ✅ 验证所有脚本可独立运行

## 最终产出物

| 文件 | 说明 |
|------|------|
| `plan.md` | 29步重构计划 |
| `requirements.txt` | Python 依赖 |
| `README.md` | 快速开始指南 |
| `verify_all.sh` | 一键验证脚本 |
