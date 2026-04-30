#!/usr/bin/env python3
"""
18-export-llm.py — LLM checkpoint 导出为 HuggingFace 格式

## 功能
  将训练好的 LLM checkpoint 导出为 HuggingFace 兼容格式，
  便于使用 transformers 库加载、发布到 HuggingFace Hub 或部署。

## 使用方式
  Smoke test:
    python 18-export-llm.py --smoke

  正式导出（float32 精度）:
    python 18-export-llm.py \\
        --model_dir     checkpoints/pretrain/final_model \\
        --tokenizer_dir models/tokenizer \\
        --output_dir    models/llm_export \\
        --dtype         float32

  导出为 float16（节省磁盘和内存）:
    python 18-export-llm.py ... --dtype float16

## 输出目录结构
  models/llm_export/
    config.json              ← HF 兼容格式的模型配置
    model.safetensors        ← 模型权重（优先 safetensors，回退 pytorch_model.bin）
    tokenizer.json           ← tokenizer（从 tokenizer_dir 复制）
    tokenizer_config.json    ← tokenizer 配置
    special_tokens_map.json  ← 特殊 token 映射
    model_card.md            ← 自动生成的模型说明卡片

## safetensors vs pytorch_model.bin
  优先使用 safetensors 格式（pip install safetensors）：
    - 加载更快（内存映射，不需要完整反序列化）
    - 更安全（不执行任意代码）
    - HuggingFace Hub 推荐格式
  若未安装 safetensors，回退到 pytorch_model.bin（torch.save）。

## HF config.json 字段映射
  本项目 LLMConfig 字段 → HF 标准字段名（兼容 transformers）：
    hidden_size → hidden_size
    num_layers  → num_hidden_layers
    num_heads   → num_attention_heads
    num_kv_heads→ num_key_value_heads
    max_seq_len → max_position_embeddings
    rope_theta  → rope_theta
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import shutil
import tempfile
import torch

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config
from llm_from0.transformer import LLM
from llm_from0.utils import json_dump


def export_to_hf_format(
    model:         "LLM",
    tokenizer_dir: str,
    output_dir:    str,
    dtype_str:     str = "float32",
) -> str:
    """
    将 LLM 导出为 HuggingFace-compatible 目录结构。

    步骤：
      1. 将模型权重转换为目标精度，保存为 safetensors 或 pytorch_model.bin
      2. 生成 HF 格式的 config.json（字段名与 HF 标准对齐）
      3. 从 tokenizer_dir 复制 tokenizer 相关文件
      4. 自动生成 model_card.md（含参数量、架构信息）

    参数:
        model:         已训练的 LLM 模型
        tokenizer_dir: tokenizer 目录（含 tokenizer.json 等）
        output_dir:    导出目标目录
        dtype_str:     导出精度（"float32" / "float16" / "bfloat16"）

    返回:
        str: output_dir 路径
    """
    from pathlib import Path
    import torch
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    log = __import__("logging").getLogger("llm_from0")

    # 1. 保存权重
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    target_dtype = dtype_map.get(dtype_str, torch.float32)
    state = {k: v.to(target_dtype) for k, v in model.state_dict().items()}

    try:
        from safetensors.torch import save_file
        # tie_word_embeddings 时 lm_head.weight 与 embed_tokens.weight 共享同一 tensor
        # safetensors 不允许保存共享 tensor，需要将共享的 tensor 解绑（clone）
        state_deduped = {}
        seen_data_ptrs = {}
        for k, v in state.items():
            ptr = v.data_ptr()
            if ptr in seen_data_ptrs:
                # 已经有同地址的 tensor，clone 一份避免共享
                state_deduped[k] = v.clone()
            else:
                seen_data_ptrs[ptr] = k
                state_deduped[k] = v
        save_file(state_deduped, str(Path(output_dir) / "model.safetensors"))
        log.info("权重以 safetensors 格式保存")
    except ImportError:
        torch.save(state, str(Path(output_dir) / "pytorch_model.bin"))
        log.info("权重以 pytorch_model.bin 格式保存")

    # 2. 保存配置（HF 兼容格式）
    cfg = model.config
    hf_config = {
        "model_type":          "llm_from0",
        "architectures":       ["LLMFrom0ForCausalLM"],
        "vocab_size":          cfg.vocab_size,
        "hidden_size":         cfg.hidden_size,
        "num_hidden_layers":   cfg.num_layers,
        "num_attention_heads": cfg.num_heads,
        "num_key_value_heads": cfg.num_kv_heads,
        "intermediate_size":   cfg.intermediate_size,
        "max_position_embeddings": cfg.max_seq_len,
        "rope_theta":          cfg.rope_theta,
        "hidden_act":          "silu",
        "norm_eps":            cfg.norm_eps,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "torch_dtype":         dtype_str,
        "transformers_version": "4.x",
    }
    json_dump(hf_config, str(Path(output_dir) / "config.json"))

    # 3. 复制 tokenizer 文件
    tok_dir = Path(tokenizer_dir)
    if tok_dir.exists():
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = tok_dir / fname
            if src.exists():
                shutil.copy(src, Path(output_dir) / fname)
        log.info(f"tokenizer 文件已复制")
    else:
        log.warning(f"tokenizer 目录不存在: {tokenizer_dir}")

    # 4. 生成 model card
    params = model.count_params()
    pe     = cfg.estimate_params()
    card   = f"""# LLM From0

## 模型信息
- **架构**: Decoder-only Transformer（from0-buildllm）
- **参数量**: {params['total_M']:.2f}M（total），{params['trainable_M']:.2f}M（可训练）
- **词表大小**: {cfg.vocab_size:,}
- **层数**: {cfg.num_layers}
- **Hidden Size**: {cfg.hidden_size}
- **Attention Heads**: {cfg.num_heads}（Q）/ {cfg.num_kv_heads}（KV，GQA）
- **上下文长度**: {cfg.max_seq_len}

## 参数分布
| 组件 | 参数量 |
|------|--------|
| Embedding | {pe['embedding_M']:.2f}M |
| Attention | {pe['attention_M']:.2f}M |
| MLP (SwiGLU) | {pe['mlp_M']:.2f}M |
| Norm | {pe['norm_M']:.3f}M |
| LM Head | {pe['lm_head_M']:.2f}M |
| **Total** | **{pe['total_M']:.2f}M** |

## 限制
- 本模型为教学用途小型模型，不适合生产环境部署。
- 能力受限于训练数据规模和质量。

## 导出信息
- 精度: {dtype_str}
- 格式: HuggingFace-compatible
"""
    (Path(output_dir) / "model_card.md").write_text(card, encoding="utf-8")
    log.info(f"导出完成: {output_dir}")
    return output_dir


def parse_args():
    p = argparse.ArgumentParser(description="LLM 导出为 HuggingFace 格式")
    p.add_argument("--smoke",         action="store_true")
    p.add_argument("--model_dir",     default="checkpoints/pretrain/final_model")
    p.add_argument("--tokenizer_dir", default="models/tokenizer")
    p.add_argument("--output_dir",    default="models/llm_export")
    p.add_argument("--dtype",         default="float32",
                   choices=["float32","float16","bfloat16"])
    p.add_argument("--profile",       default="tiny", help="smoke 时用")
    return p.parse_args()


def main():
    args = parse_args()
    log  = setup_logging()

    if args.smoke:
        log.info("=== 18-export-llm.py smoke test ===")
        cfg   = get_llm_config(args.profile)
        model = LLM(cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            export_to_hf_format(model, "/nonexistent_tok", tmpdir, dtype_str="float32")
            files = list(Path(tmpdir).iterdir())
            log.info(f"导出文件: {[f.name for f in files]}")
            assert (Path(tmpdir) / "config.json").exists()
            assert (Path(tmpdir) / "model_card.md").exists()
            # 读取 config 验证
            with open(Path(tmpdir) / "config.json") as f:
                hf_cfg = json.load(f)
            assert hf_cfg["model_type"] == "llm_from0"
            log.info(f"[OK] config.json: vocab={hf_cfg['vocab_size']}, layers={hf_cfg['num_hidden_layers']}")
        print("\n[OK] 18-export-llm.py smoke test 通过\n")
        return

    if not Path(args.model_dir).exists():
        print(f"模型目录不存在: {args.model_dir}")
        sys.exit(1)

    model = LLM.from_pretrained(args.model_dir)
    export_to_hf_format(model, args.tokenizer_dir, args.output_dir, args.dtype)
    log.info(f"导出完成: {args.output_dir}")


if __name__ == "__main__":
    main()
