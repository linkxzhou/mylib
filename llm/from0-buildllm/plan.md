# 从 0 实现 LLM 到多模态小模型重构计划

## 目标

参考当前 `readme.md`、现有训练代码、MiniMind / MiniMind-V 的小模型路线，以及 HuggingFace SmolVLM 等更前沿的小型 VLM 设计，将项目重构为一套按学习路径排列的脚本：

```text
{idx}-{功能}.py
```

目标不是固定 20 个文件，而是按从 **LLM 训练 → 指令微调 → 对齐 → 推理部署 → 视觉多模态扩展** 的完整路径逐步展开。初版建议扩展为 **29 个步骤**，最终实现一个约 **100M 参数级别** 的中文小型 LLM / VLM。

## 参数规模目标

| 模型阶段 | 目标参数量 | 说明 |
| --- | ---: | --- |
| 纯文本 Base LLM | 60M-100M | 从零训练，便于单卡/消费级 GPU/MPS 实验 |
| SFT/Chat LLM | 60M-100M | 在 Base LLM 上做指令微调和偏好对齐 |
| VLM 总参数 | 80M-150M | LLM + 视觉编码器 + projector，尽量控制在 100M 左右 |
| 可训练参数 | 1M-30M | 多模态阶段优先冻结视觉编码器和大部分 LLM，只训练 projector / LoRA / 首尾层 |

> 注：MiniMind-V 公开路线中有 65M 级 VLM；HuggingFace SmolVLM 已做到 256M/500M 级别。这里的目标更偏教学与轻量复现，因此以 100M 左右为主要约束。

## 技术路线参考

1. **MiniMind / MiniMind-V**
   - 小型 Decoder-only LLM。
   - 视觉侧使用 CLIP / SigLIP / SigLIP2 类视觉编码器。
   - 通过 `vision_projector` 将 image tokens 映射到 LLM hidden size。
   - 训练分为 LLM 预训练、LLM SFT、VLM projector pretrain、VLM SFT。
   - 常见冻结策略：只训 projector，或 projector + LLM 首尾层。

2. **LLaVA 系列思想**
   - 视觉编码器 + MLP projector + 语言模型。
   - 第一阶段图文对齐，第二阶段视觉指令微调。
   - 对小模型而言，重点是压缩 image token 数量和减少可训练参数。

3. **HuggingFace SmolVLM 思想**
   - 小型多模态模型，支持图像+文本输入、文本输出。
   - 视觉编码器常采用 SigLIP 类模型，语言侧为小型 decoder。
   - 强调高效数据配比、低显存推理、Transformers/ONNX/WebGPU 友好。

4. **Qwen2-VL / Qwen2.5-VL 等前沿思想的轻量借鉴**
   - 动态分辨率、视觉 token 压缩、多图输入、视频帧输入是方向。
   - 本项目先实现固定分辨率单图 VQA，再逐步扩展多图和视频帧。

5. **大模型合成高质量数据**
   - 用强教师模型生成 textbook-quality 预训练数据、指令数据、偏好数据和图文问答数据。
   - 小模型训练不盲目追求数据量，而是优先追求高质量、多样性、可过滤、可复现。
   - 对约 100M 参数模型，合成数据要更短、更干净、更结构化，避免长链路噪声和幻觉污染。

## 当前代码概览

| 当前文件 | 主要功能 | 重构处理 |
| --- | --- | --- |
| `1-train_tokenizer.py` | BPE Tokenizer 训练 | 迁移为 `3-tokenizer.py` |
| `2-data_preprocessing.py` | 预训练数据处理 | 迁移为 `9-pretrain-data.py` |
| `3-pretrain.py` | LLM 预训练 | 迁移为 `10-pretrain.py` |
| `4-sft_data_preprocessing.py` | SFT 数据处理 | 迁移为 `11-sft-data.py` |
| `5-myfull_sft.py` | 全量 SFT | 迁移为 `12-full-sft.py` |
| `6-eval.py` | 评估与生成 | 拆为 `15-eval.py`、`16-infer.py` |
| `7-mydpo_sft.py` | DPO | 迁移为 `14-dpo.py` 并补齐依赖 |
| `8-mylora_sft.py` | LoRA SFT | 迁移为 `13-lora-sft.py` 并补齐依赖 |
| `9-mychat.py` | Gradio 聊天 | 迁移为 `17-chat-ui.py` |
| `10-myapi.py` | API 服务空壳 | 后移为 `28-api-server.py` |
| `11-mcpserver.py` | 旧空壳文件 | 不纳入重构主线，后续可删除或归档 |
| `pre_configurator.py` | 配置、日志、设备检测 | 抽入公共包与 `1-config.py` |
| `pre_utils.py` | 数据工具 | 抽入公共包与 `2-utils.py` |
| `pre_pretrainconfig.py` | 模型配置 | 抽入 `4-model-config.py` |
| `pre_attention.py` | RoPE / Attention | 拆入 `5-position-encoding.py`、`6-attention.py` |
| `pre_moe.py` | MoE | 迁移为 `7-moe.py` |
| `pre_transformer.py` | Transformer 主体 | 迁移为 `8-transformer.py` |

## 重构原则

1. **编号即学习路线**：从 LLM 基础组件开始，最后扩展到 VLM。
2. **先纯文本，后多模态**：先得到可用的 100M 以内 LLM，再接入视觉。
3. **小模型优先**：默认配置服务于 100M 左右训练和推理。
4. **公共包承载可复用逻辑**：编号文件作为脚本入口，真实实现放到 `llm_from0/`。
5. **多模态轻量化**：冻结视觉编码器，优先训练 projector；必要时使用 LoRA。
6. **兼容 HuggingFace**：导出时尽量支持 `transformers` 风格目录和配置。

## 目标文件规划：29 步

### LLM 基础与训练阶段

| 编号 | 文件名 | 功能定位 | 来源/说明 |
| --- | --- | --- | --- |
| 1 | `1-config.py` | 全局配置、路径、日志、设备检测、100M 模型默认配置 | 从 `pre_configurator.py` 提取 |
| 2 | `2-utils.py` | 文本清洗、数据读取、二进制保存、通用工具 | 从 `pre_utils.py` 提取 |
| 3 | `3-tokenizer.py` | 从零训练 BPE/SentencePiece Tokenizer | 由 `1-train_tokenizer.py` 整理 |
| 4 | `4-model-config.py` | LLM/VLM 配置类、参数量估算、配置校验 | 从 `pre_pretrainconfig.py` 扩展 |
| 5 | `5-position-encoding.py` | RoPE、NTK-aware RoPE、位置编码实验 | 合并位置编码相关逻辑 |
| 6 | `6-attention.py` | MHA/GQA、KV Cache、Flash Attention 适配 | 从 `pre_attention.py` 提取 |
| 7 | `7-moe.py` | Tiny MoE，可选专家层实验 | 从 `pre_moe.py` 整理 |
| 8 | `8-transformer.py` | RMSNorm、MLP、Block、Decoder-only Transformer | 从 `pre_transformer.py` 整理 |
| 9 | `9-pretrain-data.py` | 预训练语料清洗、tokenize、保存 `.bin` | 由 `2-data_preprocessing.py` 整理 |
| 10 | `10-pretrain.py` | LLM 预训练、断点保存、Accelerate 支持 | 由 `3-pretrain.py` 整理 |
| 11 | `11-sft-data.py` | 指令数据清洗、chat template、label mask | 由 `4-sft_data_preprocessing.py` 整理 |
| 12 | `12-full-sft.py` | 全参数 SFT | 由 `5-myfull_sft.py` 整理 |
| 13 | `13-lora-sft.py` | LoRA / QLoRA 微调 | 由 `8-mylora_sft.py` 修复 |
| 14 | `14-dpo.py` | DPO / ORPO 偏好对齐 | 由 `7-mydpo_sft.py` 修复 |
| 15 | `15-eval.py` | PPL、loss、固定问答集、生成质量评估 | 由 `6-eval.py` 拆分 |
| 16 | `16-infer.py` | 命令行推理、采样、流式输出 | 从评估/聊天脚本提取 |
| 17 | `17-chat-ui.py` | Gradio 文本聊天界面 | 由 `9-mychat.py` 整理 |
| 18 | `18-export-llm.py` | LLM checkpoint 导出、HF 格式转换、量化准备 | 原 `20-export.py` 前移为 LLM 专用导出 |

### 多模态 VLM 阶段

| 编号 | 文件名 | 功能定位 | 来源/说明 |
| --- | --- | --- | --- |
| 19 | `19-vision-encoder.py` | 加载/封装 SigLIP、CLIP、SigLIP2 视觉编码器 | 新增，多模态起点 |
| 20 | `20-image-processor.py` | 图片读取、resize、normalize、patch/token 处理 | 新增 |
| 21 | `21-vlm-config.py` | VLM 配置：image size、vision dim、projector、冻结策略 | 新增 |
| 22 | `22-vision-projector.py` | Linear/MLP/LayerNorm projector，将视觉 token 映射到 LLM | 新增，参考 MiniMind-V projector |
| 23 | `23-vlm-model.py` | LLM + Vision Encoder + Projector 的 VLM 主模型 | 新增 |
| 24 | `24-vlm-data.py` | 图文 caption/VQA/SFT 数据读取，支持 parquet/jsonl | 新增，参考 MiniMind-V 数据格式 |
| 25 | `25-vlm-pretrain.py` | 图文对齐预训练：冻结 LLM/视觉侧，只训练 projector | 新增 |
| 26 | `26-vlm-sft.py` | 视觉指令微调：VQA、OCR、图像描述、图文问答 | 新增 |
| 27 | `27-vlm-eval-infer.py` | 多模态评估、单图问答、图片描述、可视化 demo | 新增 |
| 28 | `28-api-server.py` | HTTP API，支持文本和图片输入 | 由 `10-myapi.py` 扩展 |
| 29 | `29-export-vlm.py` | VLM 导出、HF/ONNX/WebGPU/量化部署准备 | 新增，替代原 `20-export.py` |

## 29 步详细实施安排（Team Leader 版）

> 执行原则：每一步都先用 `tiny` 配置跑通，再切到 `small-100m` 配置。每个脚本必须有 `--help`、默认小样本 smoke test、日志输出、明确输入输出路径。编号脚本只做入口，核心实现放入 `llm_from0/`。

### 1. `1-config.py` — 全局配置与设备适配

- **目标**：建立统一配置入口，后续所有脚本不再散落硬编码路径和超参。
- **具体事项**：
  - 定义 `tiny`、`small-60m`、`small-100m` 三档 LLM 配置。
  - 定义 VLM 配置模板：`image_size`、`vision_encoder`、`image_tokens`、`freeze_*`。
  - 统一目录：`datasets/`、`outputs/`、`checkpoints/`、`logs/`、`models/`。
  - 自动检测 `cuda/mps/cpu`，给出推荐 `batch_size`、`dtype`、`num_workers`。
  - 输出当前配置快照到 `outputs/config_snapshot.json`。
- **验收标准**：`python 1-config.py --profile tiny` 能打印完整配置、参数量估算和设备建议。
- **风险点**：配置项过多会失控；所有配置必须支持默认值和命令行覆盖。

### 2. `2-utils.py` — 通用工具与数据基础能力

- **目标**：沉淀文件读取、文本清洗、去重、保存、日志、随机种子等公共能力。
- **具体事项**：
  - 支持 `json/jsonl/txt/parquet/csv` 的流式读取。
  - 实现中文文本基础清洗：空白、重复标点、异常字符、长度过滤。
  - 实现 `sha1` 去重、简单 n-gram 重复度检测、schema 校验。
  - 实现 `.bin` token 保存与读取工具，避免训练脚本重复实现。
  - 提供 `set_seed()`、`count_file_lines()`、`safe_mkdir()`、`json_dump()`。
- **验收标准**：用 10 条样例数据能完成读取、清洗、去重、保存闭环。
- **风险点**：清洗过度会损失信息；先保守过滤，记录被过滤原因。

### 3. `3-tokenizer.py` — Tokenizer 训练

- **目标**：训练适合中文小模型的 tokenizer，并兼容 HuggingFace 加载。
- **具体事项**：
  - 支持 BPE / SentencePiece Unigram，默认 BPE。
  - 准备 tokenizer 语料采样策略：中文、英文、代码、数学符号混合。
  - 固定特殊 token：`<pad>`、`<unk>`、`<bos>`、`<eos>`、`<image>`、`<im_start>`、`<im_end>`。
  - 输出 `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`。
  - 评估压缩率、unk 比例、常见中文/英文/代码样例切分效果。
- **验收标准**：`AutoTokenizer.from_pretrained()` 可加载，编码/解码一致，`<image>` 不被拆分。
- **风险点**：词表过小影响表达，过大增加 embedding 参数；100M 模型建议先用 `16000-32000`。

### 4. `4-model-config.py` — 模型配置与参数量估算

- **目标**：统一 LLM/VLM 配置类，能准确估算参数量和检查非法配置。
- **具体事项**：
  - 定义 `LLMConfig`：层数、维度、头数、GQA、词表、RoPE、dropout。
  - 定义 `VLMConfig`：视觉维度、projector 类型、图像 token 数、冻结策略。
  - 提供 `estimate_params()`，分项显示 embedding、attention、mlp、lm_head、projector 参数。
  - 校验 `hidden_size % num_heads == 0`、`num_heads % num_kv_heads == 0`。
- **验收标准**：`tiny`、`60m`、`100m` 三档配置参数量误差可解释。
- **风险点**：参数量目标要包含 embedding；权重共享策略需明确。

### 5. `5-position-encoding.py` — RoPE 与位置编码实验

- **目标**：实现可复用 RoPE，为小模型长上下文打基础。
- **具体事项**：
  - 实现标准 RoPE 预计算和应用函数。
  - 保留 NTK-aware / rope scaling 接口，但默认关闭。
  - 写最小单元测试：输入输出 shape、device、dtype 一致。
  - 用可视化/打印方式验证不同位置的 cos/sin 不异常。
- **验收标准**：在 CPU/MPS/CUDA 上 shape 正确，能被 attention 调用。
- **风险点**：dtype/device 不一致容易导致训练报错。

### 6. `6-attention.py` — Attention、GQA、KV Cache

- **目标**：实现适合小 LLM 的注意力模块，并支持训练和推理。
- **具体事项**：
  - 实现 MHA/GQA，默认 GQA 降低 KV 参数和推理成本。
  - 支持 causal mask、padding mask、dropout。
  - 支持 PyTorch SDPA/Flash Attention 自动选择。
  - 实现 KV Cache 接口，供 `16-infer.py` 使用。
  - 增加 tiny 输入前向测试和显存统计。
- **验收标准**：随机 batch 前向输出 shape 正确；开启/关闭 cache 生成结果一致。
- **风险点**：mask 维度和 cache position 最容易出错，必须小样本验证。

### 7. `7-moe.py` — Tiny MoE 可选实验

- **目标**：保留 MoE 学习入口，但不作为 100M 主线必选项。
- **具体事项**：
  - 实现 Top-1/Top-2 gate、专家 FFN、负载均衡 loss。
  - 默认关闭 MoE，主线先用 Dense MLP。
  - 提供 `--enable_moe` 实验开关。
  - 对比 dense 与 moe 的参数量、速度、loss。
- **验收标准**：MoE 开关不影响默认训练；开启时能跑通 tiny batch。
- **风险点**：小数据下 MoE 容易不稳定，不进入第一阶段主线。

### 8. `8-transformer.py` — Decoder-only LLM 主体

- **目标**：完成可训练、可生成、可导出的 LLM 主模型。
- **具体事项**：
  - 实现 Embedding、N 层 TransformerBlock、RMSNorm、LM Head。
  - 支持权重共享 `tie_word_embeddings`。
  - 前向返回 `loss/logits/past_key_values`。
  - 实现 `generate()`：greedy、temperature、top-k、top-p。
  - 支持 `save_pretrained()` / `from_pretrained()` 的内部格式。
- **验收标准**：随机数据可训练 loss 下降；单步 generate 不报错。
- **风险点**：训练和推理接口要统一，避免后续 eval/chat 重复造轮子。

### 9. `9-pretrain-data.py` — 预训练数据处理

- **目标**：将公开文本和合成 textbook 数据转成 LLM 预训练 token 文件。
- **具体事项**：
  - 支持公开语料和合成语料混合采样。
  - 执行清洗、去重、长度过滤、tokenize、拼接、切块。
  - 输出 `train.bin`、`valid.bin`、`meta.json`。
  - 记录 token 数、样本数、平均长度、过滤比例。
  - 支持 `--max_samples` 做小规模 smoke test。
- **验收标准**：100 条样本可生成 `.bin`，`10-pretrain.py` 能读取。
- **风险点**：预训练数据格式必须稳定，否则 checkpoint 难复现。

### 10. `10-pretrain.py` — LLM 预训练

- **目标**：训练 Base LLM，先跑通 tiny，再训练 60M/100M。
- **具体事项**：
  - 实现 Dataset、DataLoader、训练循环、梯度累积、混合精度。
  - 支持 checkpoint：模型、优化器、scheduler、step、config。
  - 每隔固定 step 输出 train/valid loss、tokens/sec、显存。
  - 支持 `accelerate launch`，但单进程也能运行。
  - 默认先用 1k step 验证 loss 下降。
- **验收标准**：tiny 配置在小数据上能明显 overfit；正式配置 loss 稳定下降。
- **风险点**：学习率、warmup、batch token 数对小模型影响很大。

### 11. `11-sft-data.py` — 指令数据与合成 SFT 数据处理

- **目标**：构建 chat template 格式的 SFT 数据。
- **具体事项**：
  - 支持 alpaca/sharegpt/self-instruct/evol-instruct 风格输入。
  - 统一输出 `messages: [{role, content}]`。
  - 实现 label mask：只训练 assistant 部分。
  - 加入合成数据质量过滤：长度、重复、空答案、模板化答案。
  - 输出 `sft_train.jsonl`、`sft_valid.jsonl` 或 tokenized `.bin`。
- **验收标准**：抽样打印 20 条样本，能清楚看到 prompt 和 label mask。
- **风险点**：mask 错误会让模型学用户输入，必须重点检查。

### 12. `12-full-sft.py` — 全参数 SFT

- **目标**：在 Base LLM 上进行全参数指令微调，得到 Chat LLM 基线。
- **具体事项**：
  - 加载 `10-pretrain.py` checkpoint。
  - 使用 SFT dataset 和 label mask 计算 loss。
  - 降低学习率，默认短 epoch，避免灾难性遗忘。
  - 保存 `sft_full_*` checkpoint。
  - 训练后自动跑固定 prompt 生成样例。
- **验收标准**：模型能按指令格式回答，固定问题明显优于 base。
- **风险点**：100M 小模型容量有限，SFT 数据要短、干净、风格统一。

### 13. `13-lora-sft.py` — LoRA/QLoRA 微调

- **目标**：提供低成本微调路径，便于多实验并减少显存。
- **具体事项**：
  - 自动定位 attention/MLP 中的 Linear 层作为 LoRA target。
  - 支持配置 `r/alpha/dropout/target_modules`。
  - 保存 adapter 和 merged model 两种产物。
  - 与全参 SFT 在同一验证集对比 loss 和生成效果。
- **验收标准**：只训练 LoRA 参数，参数占比打印清楚，能 merge 推理。
- **风险点**：target_modules 选错会导致训练无效。

### 14. `14-dpo.py` — 偏好对齐

- **目标**：用少量高质量 chosen/rejected 数据改善回答偏好。
- **具体事项**：
  - 支持 DPO/ORPO 数据格式。
  - 可由强模型生成多候选答案，再用规则和模型评分筛选偏好对。
  - 加载 SFT 模型作为 policy，必要时复制 reference。
  - 控制训练步数，防止小模型偏好过拟合。
- **验收标准**：固定偏好测试集中 chosen logprob 优于 rejected。
- **风险点**：偏好数据质量差会快速带偏模型。

### 15. `15-eval.py` — 文本评估

- **目标**：形成稳定的文本模型验收脚本。
- **具体事项**：
  - 计算 valid loss、perplexity。
  - 固定中文问答、数学、代码、常识、拒答样例集。
  - 支持强模型打分生成结果，但本地规则评估也能运行。
  - 输出 `eval_report.json` 和 Markdown 摘要。
- **验收标准**：每次训练后可复用同一评估集横向比较。
- **风险点**：不要只看主观样例，至少保留 loss/PPL 指标。

### 16. `16-infer.py` — 命令行推理

- **目标**：提供最小可用的文本推理入口。
- **具体事项**：
  - 支持加载 base/sft/lora/merged checkpoint。
  - 支持流式输出、top-p、top-k、temperature、repetition penalty。
  - 支持 KV Cache 开关和最大新 token 控制。
  - 增加 `--interactive` 进入命令行聊天。
- **验收标准**：单条 prompt 和交互模式都能正常输出。
- **风险点**：生成超长和重复是小模型常见问题，需要默认安全参数。

### 17. `17-chat-ui.py` — Gradio 文本聊天

- **目标**：给非命令行用户一个轻量 Web UI。
- **具体事项**：
  - 复用 `16-infer.py` 推理逻辑，不重复加载代码。
  - 支持模型路径、temperature、max_new_tokens 配置。
  - 显示当前设备、模型参数量、响应耗时。
  - 保留多轮历史，但限制最大上下文长度。
- **验收标准**：浏览器可聊天，历史上下文可控，不再使用 ASCII 假 tokenizer。
- **风险点**：UI 不能成为核心逻辑来源，只做包装。

### 18. `18-export-llm.py` — LLM 导出

- **目标**：将训练 checkpoint 整理为标准部署产物。
- **具体事项**：
  - 导出 HF 风格目录：`config.json`、权重、tokenizer 文件。
  - 支持 fp32/fp16/bf16 权重转换。
  - 预留 int8/int4 量化接口。
  - 输出模型卡片草稿：参数量、训练数据、限制。
- **验收标准**：导出目录能被本项目推理脚本重新加载。
- **风险点**：HF 完全兼容可分阶段做，先保证内部格式稳定。

### 19. `19-vision-encoder.py` — 视觉编码器封装

- **目标**：接入冻结视觉编码器，作为 VLM 输入端。
- **具体事项**：
  - 支持 CLIP/SigLIP/SigLIP2，默认先选最容易加载的小版本。
  - 统一输出 `image_embeds: [B, N, Dv]`。
  - 冻结参数并打印视觉参数量。
  - 保存视觉 encoder 配置到 VLM config。
- **验收标准**：输入一张图片能输出固定 shape embedding。
- **风险点**：严格 100M 参数时需选择 tiny/small vision encoder。

### 20. `20-image-processor.py` — 图像预处理

- **目标**：统一图片读取和变换，避免训练/推理不一致。
- **具体事项**：
  - 支持 jpg/png/webp，统一 RGB。
  - 实现 resize/crop/normalize，与视觉 encoder 预训练配置一致。
  - 支持 batch collate 和异常图片跳过。
  - 输出调试图和 tensor shape。
- **验收标准**：同一图片在训练和推理阶段得到一致预处理结果。
- **风险点**：normalize 参数不匹配会严重影响 VLM 效果。

### 21. `21-vlm-config.py` — VLM 配置

- **目标**：管理 LLM、vision encoder、projector、训练冻结策略。
- **具体事项**：
  - 定义 image token 数、vision hidden、llm hidden、projector 类型。
  - 定义 special token：`<image>`、`<image_start>`、`<image_end>`。
  - 定义冻结策略：`freeze_vision`、`freeze_llm`、`train_projector`、`train_lora`。
  - 估算总参数和可训练参数。
- **验收标准**：打印 VLM 参数分布，明确可训练参数比例。
- **风险点**：配置必须和 tokenizer special token 对齐。

### 22. `22-vision-projector.py` — 视觉 Projector

- **目标**：把视觉 token 映射到 LLM hidden space。
- **具体事项**：
  - 实现 `Linear`、`LayerNorm+Linear`、`2-layer MLP` 三种 projector。
  - 支持可选 token pooling/downsample，将 256 tokens 降到 64/128。
  - 初始化策略稳定，避免一开始破坏 LLM 表示。
  - 单独训练/保存 projector 权重。
- **验收标准**：随机 image_embeds 输入后输出 `[B, Ni, Hllm]`。
- **风险点**：image token 太多会挤占小模型上下文。

### 23. `23-vlm-model.py` — VLM 主模型

- **目标**：打通 image + text 到 text output 的模型结构。
- **具体事项**：
  - 加载 LLM、vision encoder、projector。
  - 将 `<image>` 占位符替换为 projected image tokens。
  - 构造 multimodal attention mask 和 labels。
  - 支持纯文本输入，保证 LLM 能力不被破坏。
  - 实现 `generate(image, prompt)`。
- **验收标准**：无图文本推理、有图问答都能跑通 tiny case。
- **风险点**：labels 对齐复杂，image tokens 不应计算语言 loss。

### 24. `24-vlm-data.py` — 图文数据与合成数据导入

- **目标**：统一 caption、VQA、图文指令数据格式。
- **具体事项**：
  - 支持 MiniMind-V 类 parquet/jsonl 数据。
  - 定义标准样本：`image_path/messages/task_type/source/quality_score`。
  - 导入强 VLM 合成 caption/VQA 数据。
  - 按任务类型分层采样：caption、VQA、OCR、reasoning。
  - 检查图片存在性、尺寸、损坏文件。
- **验收标准**：抽样可视化 20 条图文样本，文本和图片匹配。
- **风险点**：图文错配比文本噪声更致命，必须做抽检。

### 25. `25-vlm-pretrain.py` — Projector 图文对齐预训练

- **目标**：冻结 LLM 和视觉侧，只训练 projector 对齐图文空间。
- **具体事项**：
  - 使用 caption 数据：图片 -> 简短描述。
  - 默认 `freeze_llm=1`、`freeze_vision=1`、`train_projector=1`。
  - 使用短序列和小 batch，观察 loss 是否快速下降。
  - 保存 `pretrain_vlm_projector.pth`。
- **验收标准**：固定图片能生成相关但可能粗糙的描述。
- **风险点**：caption 太长会使 projector 学不到稳定对齐。

### 26. `26-vlm-sft.py` — 视觉指令微调

- **目标**：让 VLM 具备图片描述、VQA、简单推理能力。
- **具体事项**：
  - 混合 caption、VQA、OCR、reasoning 数据。
  - 冻结策略从 projector-only 开始，再尝试 projector + LoRA。
  - 控制回答长度，小模型优先学准确短答。
  - 训练后自动运行固定图片评估。
- **验收标准**：能回答图片主体、颜色、数量、简单关系问题。
- **风险点**：不要过早训练复杂 OCR/推理，先保证描述和基础 VQA。

### 27. `27-vlm-eval-infer.py` — VLM 评估与推理

- **目标**：提供单图问答和图片描述的验收入口。
- **具体事项**：
  - 支持 `--image`、`--prompt`、`--model_path`。
  - 固定评估集覆盖 caption、counting、color、OCR、reasoning。
  - 输出 Markdown 评估报告，保存图片、问题、回答、参考答案。
  - 支持可选强 VLM judge 打分。
- **验收标准**：每次 VLM 训练后能快速比较模型版本。
- **风险点**：小模型评估要重视简单能力，不要只测复杂推理。

### 28. `28-api-server.py` — HTTP API 服务

- **目标**：提供文本和图文推理服务，仅保留 HTTP API。
- **具体事项**：
  - 使用 FastAPI 或轻量 HTTP server。
  - 接口：`/health`、`/generate`、`/chat`、`/vision-chat`。
  - 支持图片上传或 base64 输入。
  - 加入并发限制、最大 token 限制、错误返回格式。
  - 启动时打印模型路径、设备、参数量。
- **验收标准**：curl 可调用文本和图文接口。
- **风险点**：服务端不要在每次请求重复加载模型。

### 29. `29-export-vlm.py` — VLM 导出与部署整理

- **目标**：整理最终 VLM 产物，便于复现和部署。
- **具体事项**：
  - 导出 LLM、vision encoder 配置、projector 权重、tokenizer。
  - 生成 `model_card.md`：模型规模、数据来源、合成数据说明、限制。
  - 支持合并 LoRA/projector 权重。
  - 预留 ONNX/WebGPU/量化转换入口。
  - 生成最小推理 demo 配置。
- **验收标准**：导出目录可被 `27-vlm-eval-infer.py` 和 `28-api-server.py` 加载。
- **风险点**：VLM 组件多，导出时必须记录版本和配置快照。

## 建议目录结构

```text
from0-buildllm/
├── 1-config.py
├── 2-utils.py
├── 3-tokenizer.py
├── 4-model-config.py
├── 5-position-encoding.py
├── 6-attention.py
├── 7-moe.py
├── 8-transformer.py
├── 9-pretrain-data.py
├── 10-pretrain.py
├── 11-sft-data.py
├── 12-full-sft.py
├── 13-lora-sft.py
├── 14-dpo.py
├── 15-eval.py
├── 16-infer.py
├── 17-chat-ui.py
├── 18-export-llm.py
├── 19-vision-encoder.py
├── 20-image-processor.py
├── 21-vlm-config.py
├── 22-vision-projector.py
├── 23-vlm-model.py
├── 24-vlm-data.py
├── 25-vlm-pretrain.py
├── 26-vlm-sft.py
├── 27-vlm-eval-infer.py
├── 28-api-server.py
├── 29-export-vlm.py
├── llm_from0/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── tokenizer.py
│   ├── model_config.py
│   ├── modeling_llm.py
│   ├── data_text.py
│   ├── train_text.py
│   ├── inference_text.py
│   ├── vision_encoder.py
│   ├── image_processor.py
│   ├── modeling_vlm.py
│   ├── data_vlm.py
│   ├── train_vlm.py
│   └── export.py
├── readme.md
└── plan.md
```

> 注意：`1-config.py` 这类文件名包含 `-`，不能被普通 Python `import` 直接导入。因此编号文件只做命令行入口，公共实现应放到 `llm_from0/` 包中。

## 推荐依赖关系

```text
LLM:
1-config.py
2-utils.py
3-tokenizer.py -> llm_from0/tokenizer.py
4-model-config.py -> llm_from0/model_config.py
5-position-encoding.py -> llm_from0/modeling_llm.py
6-attention.py -> llm_from0/modeling_llm.py
7-moe.py -> llm_from0/modeling_llm.py
8-transformer.py -> llm_from0/modeling_llm.py
9-pretrain-data.py -> llm_from0/data_text.py
10-pretrain.py -> llm_from0/train_text.py
11-sft-data.py -> llm_from0/data_text.py
12-full-sft.py -> llm_from0/train_text.py
13-lora-sft.py -> llm_from0/train_text.py
14-dpo.py -> llm_from0/train_text.py
15-eval.py -> llm_from0/inference_text.py
16-infer.py -> llm_from0/inference_text.py
17-chat-ui.py -> llm_from0/inference_text.py
18-export-llm.py -> llm_from0/export.py

VLM:
19-vision-encoder.py -> llm_from0/vision_encoder.py
20-image-processor.py -> llm_from0/image_processor.py
21-vlm-config.py -> llm_from0/modeling_vlm.py
22-vision-projector.py -> llm_from0/modeling_vlm.py
23-vlm-model.py -> llm_from0/modeling_vlm.py
24-vlm-data.py -> llm_from0/data_vlm.py
25-vlm-pretrain.py -> llm_from0/train_vlm.py
26-vlm-sft.py -> llm_from0/train_vlm.py
27-vlm-eval-infer.py -> llm_from0/modeling_vlm.py, llm_from0/inference_text.py
28-api-server.py -> llm_from0/inference_text.py, llm_from0/modeling_vlm.py
29-export-vlm.py -> llm_from0/export.py
```

## LLM 默认配置建议

面向约 100M 参数：

```text
vocab_size: 16000-32000
hidden_size: 512-768
num_layers: 8-12
num_heads: 8-12
num_kv_heads: 4-8
intermediate_size: 4 * hidden_size
max_seq_len: 512-2048
norm: RMSNorm
position: RoPE
attention: GQA + KV Cache
optional: MoE / LoRA / gradient checkpointing
```

## VLM 默认配置建议

面向约 100M 总参数：

```text
vision_encoder: SigLIP / CLIP / SigLIP2 tiny 或 base 冻结使用
image_size: 224 或 256
patch_size: 16 或 32
image_tokens: 64-256，优先控制 token 数
projector: LayerNorm + Linear 或 2-layer MLP
llm_hidden_size: 512-768
freeze_vision: true
freeze_llm_pretrain: true
freeze_llm_sft: 可选，只解冻首尾层或 LoRA
training_dtype: bf16/fp16
```

多模态最小可行结构：

```text
image -> vision_encoder -> image_embeds -> projector -> image_tokens_in_llm_space
text -> tokenizer -> text_tokens
[image_tokens, text_tokens] -> decoder-only LLM -> text output
```

## 数据规划

数据来源分为两类：

1. **公开数据**：用于保证语料覆盖面和真实分布。
2. **大模型合成数据**：用于补齐高质量 instruction、reasoning、caption、VQA、偏好对齐数据。

对 100M 左右的小模型，数据策略应遵循：**少而精 > 大而杂**。优先构建可解释、可过滤、可迭代的小规模高质量数据闭环。

### 纯文本数据

1. Tokenizer 数据：中文医学/通用语料、百科、问答、新闻等。
2. 预训练数据：高质量中文文本，先小规模验证，再扩大。
3. 合成预训练数据：用强模型生成 textbook-style 短文、故事、科普、代码解释、数学步骤。
4. SFT 数据：alpaca/sharegpt/中文指令数据。
5. 合成 SFT 数据：Self-Instruct / Evol-Instruct 风格生成任务、输入、答案。
6. 合成推理数据：生成带步骤解释的数学、代码、常识、多跳问答数据。
7. 偏好数据：DPO/ORPO 格式，包含 `prompt/chosen/rejected`，可由强模型生成多候选答案再打分筛选。

### 多模态数据

1. Caption 数据：`image + caption`，用于 projector 对齐。
2. 合成细粒度 caption：用 GPT-4V / Qwen-VL / InternVL 等强 VLM 生成对象、属性、关系、场景描述。
3. VQA 数据：`image + question + answer`，用于视觉问答。
4. 合成 VQA 数据：围绕图片生成描述型、定位型、计数型、推理型、OCR 型问题。
5. OCR 数据：`image + text recognition`，小模型可选。
6. 图文指令数据：多轮对话格式，类似 MiniMind-V 的 parquet/jsonl 格式。
7. 评估数据：少量固定图片和问题，先做定性评估。

### 合成数据参考论文

| 论文/项目 | 核心思想 | 对本项目的启发 |
| --- | --- | --- |
| `TinyStories` (`arXiv:2305.07759`) | 用 GPT-3.5/GPT-4 生成儿童可理解的短故事，小模型也能学到流畅语言能力 | 为 100M 内 LLM 生成短、干净、结构简单的中文故事/科普数据 |
| `Textbooks Are All You Need / phi-1` (`arXiv:2306.11644`) | 使用 textbook-quality Web 数据和 GPT-3.5 合成教材/练习训练小模型 | 合成“教材式”中文知识、代码、数学解释数据，而非随机网页语料 |
| `Self-Instruct` (`arXiv:2212.10560`) | 模型自举生成 instruction/input/output，再过滤相似和无效样本 | 用强模型批量生成中文 SFT 数据，并做去重、分类、质量过滤 |
| `WizardLM / Evol-Instruct` (`arXiv:2304.12244`) | 将简单指令逐步改写为更复杂指令 | 从简单任务演化出多约束、多步骤、复杂中文指令 |
| `Orca` (`arXiv:2306.02707`) | 小模型学习 GPT-4 的复杂解释轨迹和逐步推理过程 | 合成带 reasoning trace 的数学、代码、逻辑问答，但训练时可选择隐藏或保留步骤 |
| `LIMA` (`arXiv:2305.11206`) | 少量高质量人工/精选 SFT 数据即可显著改善对齐 | 合成数据不要只堆数量，应精选 1k-10k 高质量样本做早期 SFT |
| `LLaVA` (`arXiv:2304.08485`) | 用 GPT-4 生成多模态视觉指令数据，连接视觉编码器与 LLM | 为图片生成多轮视觉问答和指令跟随样本 |
| `ALLaVA` (`arXiv:2402.11684`) | 用 GPT-4V 合成细粒度图像标注和复杂 VQA，训练轻量 VLM | 多模态阶段优先构建高质量合成 caption/VQA，而不是盲目扩大数据 |

### 合成数据生产流水线

1. **种子收集**：准备少量真实样本、任务类别、图片和领域主题。
2. **Prompt 模板**：为故事、教材、SFT、DPO、caption、VQA 分别设计生成模板。
3. **强模型生成**：使用强 LLM/VLM 生成候选数据。
4. **规则过滤**：长度、语言、重复度、敏感词、格式合法性、JSON schema 校验。
5. **模型打分**：让强模型或 reward model 从准确性、帮助性、复杂度、多样性打分。
6. **去重聚类**：按 n-gram、embedding 相似度去重，避免模式坍缩。
7. **人工抽检**：每批至少抽检 1%-5%，优先检查高权重数据。
8. **小模型试训**：先用 1k/10k 样本验证 loss、过拟合、生成质量。
9. **迭代扩展**：按错误类型补充数据，而不是一次性生成海量数据。

### 建议数据规模

| 阶段 | 首轮规模 | 扩展规模 | 说明 |
| --- | ---: | ---: | --- |
| Tokenizer | 50MB-500MB 文本 | 1GB+ | 覆盖中文、英文、代码、符号 |
| LLM 预训练 | 10M-100M tokens | 0.5B-2B tokens | 100M 模型先验证训练闭环 |
| 合成 textbook 数据 | 10k-100k 条 | 100k-1M 条 | 高质量短文本优先 |
| SFT | 1k-10k 条 | 50k-200k 条 | 参考 LIMA 思路先少量精选 |
| DPO/ORPO | 1k-5k 对 | 10k-50k 对 | 需要严格过滤 chosen/rejected 差异 |
| VLM caption | 5k-50k 图 | 100k+ 图 | 先训练 projector 对齐 |
| VLM SFT/VQA | 5k-20k 条 | 100k-500k 条 | 按描述、计数、OCR、推理分层 |

### 数据质量标准

1. 格式可解析：所有样本必须能通过 JSON/parquet schema 校验。
2. 内容可信：知识类样本优先来自可验证来源，合成答案需要二次校验。
3. 难度分层：简单、中等、复杂样本比例可控，避免全是复杂长题。
4. 多样性：任务类型、表达方式、答案长度、领域主题都要去重和均衡。
5. 小模型友好：避免过长上下文和过多隐含知识，控制 prompt/answer 长度。
6. 防止模型坍缩：合成数据不能完全替代真实数据，应混入真实语料和人工精选样本。

## 分阶段执行计划

### 阶段一：整理 LLM 公共包

1. 新建 `llm_from0/`。
2. 抽取配置、日志、工具函数。
3. 抽取模型配置和 Transformer 主体。
4. 保持原有训练链路可运行。

### 阶段二：完成纯文本 LLM

1. `3-tokenizer.py` 训练 tokenizer。
2. `9-pretrain-data.py` 生成预训练 `.bin`。
3. `10-pretrain.py` 训练 Base LLM。
4. `11-sft-data.py` 生成指令数据，可混入强模型合成的高质量 SFT 样本。
5. `12-full-sft.py` 或 `13-lora-sft.py` 得到 Chat LLM。
6. `14-dpo.py` 做偏好对齐。
7. `15-eval.py`、`16-infer.py` 验证文本能力。

### 阶段三：接入视觉编码器

1. `19-vision-encoder.py` 加载 SigLIP/CLIP 并冻结。
2. `20-image-processor.py` 统一图片预处理。
3. `22-vision-projector.py` 实现 Linear/MLP projector。
4. `23-vlm-model.py` 将 image tokens 拼入 LLM token 序列。

### 阶段四：训练 VLM

1. `24-vlm-data.py` 支持 caption/VQA/parquet/jsonl，并支持强 VLM 合成 caption/VQA 数据导入。
2. `25-vlm-pretrain.py` 只训练 projector，完成图文语义空间对齐。
3. `26-vlm-sft.py` 做视觉指令微调。
4. 冻结策略从轻到重：
   - 只训练 projector。
   - projector + LoRA。
   - projector + LLM 首尾层。
   - 小数据实验时避免全参训练。

### 阶段五：评估、服务与导出

1. `27-vlm-eval-infer.py` 支持单图问答和图片描述。
2. `28-api-server.py` 支持 `/generate`、`/chat`、`/vision-chat`。
3. `29-export-vlm.py` 支持 HF 格式、ONNX、量化导出。

## 推荐运行顺序

### 纯文本 LLM

```bash
python 3-tokenizer.py
python 9-pretrain-data.py
accelerate launch --num_processes=1 10-pretrain.py
python 11-sft-data.py
python 12-full-sft.py
python 15-eval.py
python 16-infer.py
```

### 多模态 VLM

```bash
python 19-vision-encoder.py
python 20-image-processor.py
python 24-vlm-data.py
python 25-vlm-pretrain.py --freeze_llm 1 --freeze_vision 1
python 26-vlm-sft.py --freeze_vision 1 --train_projector 1
python 27-vlm-eval-infer.py --image path/to/image.jpg --prompt "描述这张图片"
python 28-api-server.py
```

## README 更新建议

1. 将原 `1-20` 描述更新为 `1-29`：前 18 步 LLM，后 11 步 VLM。
2. 增加 100M 参数目标说明和默认配置。
3. 增加视觉编码器下载说明：CLIP/SigLIP/SigLIP2。
4. 增加 VLM 数据格式说明：caption、VQA、parquet/jsonl，以及强 VLM 合成数据流程。
5. 增加合成数据说明：TinyStories、phi-1、Self-Instruct、Evol-Instruct、LLaVA、ALLaVA。
6. 增加训练阶段说明：LLM pretrain、LLM SFT、VLM projector pretrain、VLM SFT。
7. 增加显存建议：CPU/MPS/CUDA 下 batch size、gradient accumulation、bf16/fp16。
8. 增加导出和部署说明：HF、ONNX、量化、API。

## 风险与注意事项

1. **文件名 import 问题**：编号脚本不能直接 import，必须依赖 `llm_from0/` 公共包。
2. **参数量控制**：视觉编码器如果使用 base 级别，冻结也会计入总参数；若严格 100M，需要选 tiny/small vision encoder 或接受总参数略超。
3. **image token 数量**：小 LLM 对长视觉 token 很敏感，建议先用 64-128 个 image tokens。
4. **数据质量优先**：小 VLM 比大模型更依赖干净数据，caption/VQA 数据要先小规模人工检查。
5. **合成数据风险**：强模型生成数据可能包含幻觉、模板化、偏见和重复模式，必须过滤、抽检并混入真实数据。
6. **先跑通再扩大**：先用几百/几千条图文样本验证 loss 下降和推理闭环，再扩大数据量。
7. **避免一次性全参训练**：VLM 阶段默认冻结 vision encoder 和 LLM，只训练 projector。

## 下一步建议

优先执行以下重构：

1. 不再规划额外服务协议；`11-mcpserver.py` 后续可删除或归档。
2. 新增 `19-vision-encoder.py` 到 `27-vlm-eval-infer.py` 的多模态阶段规划。
3. 保留 `28-api-server.py` 和 `29-export-vlm.py` 作为部署与导出收尾。
4. 新建 `llm_from0/` 公共包，先抽取 LLM 基础模块。
5. 在不破坏现有 LLM 训练链路的前提下，逐步实现 VLM 最小闭环：

```text
image -> SigLIP/CLIP -> projector -> small LLM -> answer
```
