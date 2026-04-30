#!/usr/bin/env python3
"""
21-vlm-config.py — VLM 配置管理和参数摘要查看脚本

## 功能
  展示 VLM 各组件的配置参数、冻结策略和可训练参数量估算，
  支持保存 LLMConfig + VLMConfig 为 JSON 文件（供后续训练脚本加载）。

## 使用方式
  查看默认配置摘要:
    python 21-vlm-config.py

  查看所有模型规模（tiny/small-60m/small-100m）:
    python 21-vlm-config.py --all_profiles

  自定义配置并保存:
    python 21-vlm-config.py \\
        --llm_profile       small-100m \\
        --projector_type    mlp \\
        --num_image_tokens  64 \\
        --freeze_llm        2 \\
        --save_dir          configs/vlm_100m

## 配置参数说明
  --llm_profile:      LLM 规模（tiny / small-60m / small-100m）
  --vision_encoder:   视觉编码器名称（默认 CLIP ViT-B/32）
  --num_image_tokens: 投影后的视觉 token 数（经过 pooling，送入 LLM）
  --projector_type:   投影层类型（linear / ln_linear / mlp）
  --freeze_llm:       LLM 冻结策略（0=全训 / 1=只训首尾 / 2=完全冻结）
  --train_lora:       是否对 LLM 使用 LoRA

## 训练阶段与冻结策略
  Stage 1（对齐预训练）: freeze_llm=2（LLM 完全冻结），只训练 Projector
  Stage 2（指令微调）:   freeze_llm=0 或 train_lora=True

## 核心模块
  LLMConfig, VLMConfig ← llm_from0/model_config.py
  PRESETS              ← 所有模型规模预设

## 注意
  <image> token 必须提前加入 tokenizer 的特殊 token 列表，
  并确保 VLMConfig.image_token_id 与 tokenizer 返回的 id 一致。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
from llm_from0.config import setup_logging
from llm_from0.model_config import LLMConfig, VLMConfig, PRESETS, get_llm_config


def print_vlm_summary(llm_cfg: LLMConfig, vlm_cfg: VLMConfig):
    llm_pe = llm_cfg.estimate_params()
    vlm_est = vlm_cfg.estimate_trainable(llm_pe["total_M"])

    print("\n" + "="*60)
    print("  VLM 配置摘要")
    print("="*60)
    print(f"  LLM profile:       {llm_cfg.profile}")
    print(f"  LLM params:        {llm_pe['total_M']:.2f}M")
    print()
    print(f"  Vision encoder:    {vlm_cfg.vision_encoder}")
    print(f"  Image size:        {vlm_cfg.image_size} × {vlm_cfg.image_size}")
    print(f"  Vision tokens:     {vlm_cfg.num_raw_tokens} → pooling → {vlm_cfg.num_image_tokens}")
    print(f"  Vision hidden:     {vlm_cfg.vision_hidden}")
    print(f"  Projector type:    {vlm_cfg.projector_type}")
    print()
    print(f"  冻结策略:")
    freeze_desc = {0: "全参训练", 1: "只训首尾层", 2: "完全冻结"}
    print(f"    freeze_vision:   {vlm_cfg.freeze_vision}")
    print(f"    freeze_llm:      {vlm_cfg.freeze_llm} ({freeze_desc[vlm_cfg.freeze_llm]})")
    print(f"    train_projector: {vlm_cfg.train_projector}")
    print(f"    train_lora:      {vlm_cfg.train_lora}")
    if vlm_cfg.train_lora:
        print(f"      lora_r={vlm_cfg.lora_r}, lora_alpha={vlm_cfg.lora_alpha}")
    print()
    print(f"  可训练参数估算:    ~{vlm_est['trainable_M']:.2f}M / {llm_pe['total_M']:.2f}M")
    print(f"  Projector 参数:    ~{vlm_est['projector_M']:.3f}M")
    print("="*60 + "\n")


def parse_args():
    p = argparse.ArgumentParser(description="VLM 配置管理")
    p.add_argument("--llm_profile",     default="tiny", choices=list(PRESETS))
    p.add_argument("--vision_encoder",  default="openai/clip-vit-base-patch32")
    p.add_argument("--image_size",      type=int, default=224)
    p.add_argument("--num_image_tokens",type=int, default=64)
    p.add_argument("--projector_type",  default="mlp", choices=["linear","ln_linear","mlp"])
    p.add_argument("--freeze_llm",      type=int, default=2, choices=[0,1,2])
    p.add_argument("--train_lora",      action="store_true")
    p.add_argument("--save_dir",        default="", help="保存 VLM 配置到目录")
    p.add_argument("--all_profiles",    action="store_true", help="打印全部档位")
    p.add_argument("--smoke",           action="store_true", help="smoke test（只验证 import 和配置）")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging()

    if args.smoke:
        from llm_from0.model_config import get_llm_config, VLMConfig as FullVLMConfig
        cfg = get_llm_config("tiny")
        vlm = FullVLMConfig()
        print(f"[OK] 21-vlm-config.py smoke test 通过 (llm={cfg.hidden_size}H, vlm={vlm.num_image_tokens} img_tokens)\n")
        return

    if args.all_profiles:
        for profile in PRESETS:
            llm_cfg = get_llm_config(profile)
            vlm_cfg = VLMConfig(
                vision_encoder=args.vision_encoder,
                image_size=args.image_size,
                num_image_tokens=args.num_image_tokens,
                projector_type=args.projector_type,
                freeze_llm=args.freeze_llm,
                train_lora=args.train_lora,
            )
            print_vlm_summary(llm_cfg, vlm_cfg)
    else:
        llm_cfg = get_llm_config(args.llm_profile)
        vlm_cfg = VLMConfig(
            vision_encoder=args.vision_encoder,
            image_size=args.image_size,
            num_image_tokens=args.num_image_tokens,
            projector_type=args.projector_type,
            freeze_llm=args.freeze_llm,
            train_lora=args.train_lora,
        )
        print_vlm_summary(llm_cfg, vlm_cfg)

        if args.save_dir:
            llm_cfg.save(str(Path(args.save_dir) / "llm_config.json"))
            vlm_cfg.save(str(Path(args.save_dir) / "vlm_config.json"))
            print(f"配置已保存: {args.save_dir}")

        # 特殊 token 检查提示
        print("⚠️  注意：<image> token 需与 tokenizer 中的 id 对齐。")
        print("    运行 3-tokenizer.py 确认 <image> 已加入特殊 token 列表。")

    print("[OK] 21-vlm-config.py 验收通过\n")


if __name__ == "__main__":
    main()
