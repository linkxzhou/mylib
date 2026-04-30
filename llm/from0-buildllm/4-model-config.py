#!/usr/bin/env python3
"""
4-model-config.py — 模型配置与参数量估算

## 功能
  展示并验证 LLMConfig / VLMConfig 配置系统：
  - 打印 tiny / small-60m / small-100m 三档配置
  - 精确估算各组件参数量（embedding/attention/ffn/norm/lm_head）
  - 校验配置合法性（head 整除、MoE 参数等）
  - 支持自定义参数覆盖

## 使用方式
  python 4-model-config.py --smoke
  python 4-model-config.py --profile small-100m
  python 4-model-config.py --profile small-60m --hidden_size 640 --num_layers 10

## 核心逻辑
  llm_from0/model_config.py：LLMConfig、VLMConfig、estimate_params
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from llm_from0.config import setup_logging, PROFILES, LLMConfig, VLMConfig
from llm_from0.model_config import LLMConfig as FullLLMConfig, VLMConfig as FullVLMConfig


def parse_args():
    p = argparse.ArgumentParser(description="模型配置与参数量估算")
    p.add_argument("--smoke", action="store_true", help="快速 smoke test")
    p.add_argument("--profile", default="tiny",
                   choices=["tiny", "small-60m", "small-100m"],
                   help="配置档位")
    # 可选参数覆盖
    p.add_argument("--hidden_size", type=int, default=0)
    p.add_argument("--num_layers",  type=int, default=0)
    p.add_argument("--num_heads",   type=int, default=0)
    p.add_argument("--num_kv_heads",type=int, default=0)
    p.add_argument("--vocab_size",  type=int, default=0)
    p.add_argument("--max_seq_len", type=int, default=0)
    p.add_argument("--use_moe",     action="store_true")
    return p.parse_args()


def print_llm_config(cfg: FullLLMConfig, log, title: str = "LLMConfig"):
    """打印配置详情并估算参数量"""
    log.info(f"\n{'='*50}")
    log.info(f"  {title}")
    log.info(f"{'='*50}")
    log.info(f"  vocab_size:         {cfg.vocab_size}")
    log.info(f"  hidden_size:        {cfg.hidden_size}")
    log.info(f"  num_layers:         {cfg.num_layers}")
    log.info(f"  num_heads:          {cfg.num_heads}")
    log.info(f"  num_kv_heads:       {cfg.num_kv_heads}  (GQA: {cfg.num_heads//cfg.num_kv_heads}x 分组)")
    log.info(f"  intermediate_size:  {cfg.intermediate_size}")
    log.info(f"  max_seq_len:        {cfg.max_seq_len}")
    log.info(f"  use_moe:            {cfg.use_moe}")
    log.info(f"  tie_word_embeddings:{cfg.tie_word_embeddings}")
    log.info(f"  rope_theta:         {cfg.rope_theta}")

    # 参数量估算
    pe = cfg.estimate_params()
    log.info(f"\n  ── 参数量估算 ──")
    for k, v in pe.items():
        bar = "█" * int(v / pe.get("total_M", 1) * 30) if k != "total_M" else ""
        log.info(f"    {k:20s}: {v:8.3f} M  {bar}")


def validate_config(cfg: FullLLMConfig, log):
    """校验配置合法性"""
    errors = []
    if cfg.hidden_size % cfg.num_heads != 0:
        errors.append(f"hidden_size({cfg.hidden_size}) % num_heads({cfg.num_heads}) != 0")
    if cfg.num_heads % cfg.num_kv_heads != 0:
        errors.append(f"num_heads({cfg.num_heads}) % num_kv_heads({cfg.num_kv_heads}) != 0")
    if cfg.vocab_size < 256:
        errors.append(f"vocab_size({cfg.vocab_size}) 太小，建议 >= 4096")

    if errors:
        for e in errors:
            log.error(f"  [ERROR] {e}")
        return False
    log.info("\n  [OK] 配置校验通过")
    return True


def main():
    args = parse_args()
    log = setup_logging()

    if args.smoke:
        log.info("=== 4-model-config.py smoke test ===")
        # 验证三档配置全部合法
        for name in ["tiny", "small-60m", "small-100m"]:
            base = PROFILES[name]
            cfg = FullLLMConfig(
                profile=name,
                vocab_size=base.vocab_size,
                hidden_size=base.hidden_size,
                num_layers=base.num_layers,
                num_heads=base.num_heads,
                num_kv_heads=base.num_kv_heads,
                max_seq_len=base.max_seq_len,
            )
            print_llm_config(cfg, log, f"LLMConfig [{name}]")
            ok = validate_config(cfg, log)
            assert ok, f"配置 {name} 校验失败"

        # VLM 配置
        vlm = FullVLMConfig()
        log.info(f"\n=== VLMConfig ===")
        log.info(f"  vision_encoder={vlm.vision_encoder}, image_size={vlm.image_size}")
        log.info(f"  num_image_tokens={vlm.num_image_tokens}")
        log.info(f"  projector_type={vlm.projector_type}")

        print("\n[OK] 4-model-config.py smoke test 通过\n")
        return

    # ── 指定档位 ──────────────────────────────────
    base = PROFILES[args.profile]
    overrides = {
        "hidden_size": args.hidden_size or base.hidden_size,
        "num_layers":  args.num_layers  or base.num_layers,
        "num_heads":   args.num_heads   or base.num_heads,
        "num_kv_heads":args.num_kv_heads or base.num_kv_heads,
        "vocab_size":  args.vocab_size  or base.vocab_size,
        "max_seq_len": args.max_seq_len or base.max_seq_len,
        "use_moe":     args.use_moe,
    }
    cfg = FullLLMConfig(profile=args.profile, **overrides)
    print_llm_config(cfg, log, f"LLMConfig [{args.profile}]")
    valid = validate_config(cfg, log)

    if not valid:
        log.error("配置存在错误，请检查后重试")
        sys.exit(1)


if __name__ == "__main__":
    main()
