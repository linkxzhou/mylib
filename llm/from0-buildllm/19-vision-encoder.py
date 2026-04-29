#!/usr/bin/env python3
"""
19-vision-encoder.py — 视觉编码器（VisionEncoder）验证脚本

## 功能
  验证 VisionEncoder 和 VisionProjector 的加载、前向传播和 shape 正确性。
  smoke test 中使用随机 tensor 替代真实 CLIP 前向（无需下载模型）。

## 使用方式
  Smoke test（用随机 tensor 验证 projector，无需下载 CLIP 模型）:
    python 19-vision-encoder.py --smoke

  正式加载 CLIP 编码器（需要网络/本地模型）:
    python 19-vision-encoder.py --model_name openai/clip-vit-base-patch32

  测试真实图片:
    python 19-vision-encoder.py \\
        --model_name openai/clip-vit-base-patch32 \\
        --image_path /path/to/test.jpg

## 核心逻辑
  VisionEncoder  ← llm_from0/vision_encoder.py（CLIP 封装，输出 [B, N, Dv]）
  VisionProjector← llm_from0/vision_encoder.py（维度对齐 + token 压缩）

## Smoke test 验证内容
  1. 三种 projector 类型（linear/ln_linear/mlp）的形状变换正确性
     [B, N_vis, Dv] → [B, N_img, H_llm]
  2. 参数量统计正常
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import torch
from llm_from0.config import setup_logging, detect_device


def parse_args():
    p = argparse.ArgumentParser(description="视觉编码器封装")
    p.add_argument("--smoke",      action="store_true")
    p.add_argument("--model_name", default="openai/clip-vit-base-patch32",
                   help="vision encoder 名称或路径")
    p.add_argument("--image_path", default="", help="测试图片路径")
    return p.parse_args()


def main():
    args = parse_args()
    log  = setup_logging()
    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info("=== 19-vision-encoder.py smoke test ===")
        # 用随机 tensor 模拟视觉编码器（无需下载 CLIP）
        B, N, Dv = 2, 49, 768
        fake_embeds = torch.randn(B, N, Dv)
        log.info(f"[OK] 模拟视觉特征: {fake_embeds.shape}")

        # 测试 VisionProjector
        from llm_from0.vision_encoder import VisionProjector
        for ptype in ["linear", "ln_linear", "mlp"]:
            proj = VisionProjector(Dv, 128, projector_type=ptype,
                                    num_image_tokens=16, num_vis_tokens=N)
            out = proj(fake_embeds)
            assert out.shape == (B, 16, 128), f"projector {ptype} shape error: {out.shape}"
            n_params = sum(p.numel() for p in proj.parameters()) / 1e6
            log.info(f"  {ptype}: {out.shape}, params={n_params:.3f}M")

        print("\n[OK] 19-vision-encoder.py smoke test 通过\n")
        return

    # 正式加载
    try:
        from llm_from0.vision_encoder import VisionEncoder
        enc = VisionEncoder(args.model_name, freeze=True)
        log.info(f"视觉编码器加载成功: {args.model_name}")
        log.info(f"  hidden_size={enc.get_hidden_size()}, num_patches={enc.get_num_patches()}")

        if args.image_path:
            from PIL import Image
            img = Image.open(args.image_path).convert("RGB")
            pixels = enc.preprocess(img)
            embeds = enc(pixels.to(device))
            log.info(f"  图片特征: {embeds.shape}")
        else:
            # 随机 pixel values
            pixels = torch.randn(1, 3, 224, 224, device=device)
            # CLIP 需要 normalize，这里只测试形状兼容性
            log.info("  提示：使用 --image_path 测试真实图片")
    except ImportError as e:
        log.error(f"视觉编码器加载失败（需要 transformers）: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
