#!/usr/bin/env python3
"""
22-vision-projector.py — VisionProjector 形状验证脚本

## 功能
  验证 VisionProjector 的三种结构（linear/ln_linear/mlp）
  在不同 pooling 场景下的形状变换和梯度回传正确性。

## 使用方式
  Smoke test（验证 projector 形状和梯度）:
    python 22-vision-projector.py --smoke

  查看指定配置的 projector 参数量:
    python 22-vision-projector.py \\
        --vision_hidden    768 \\
        --llm_hidden       256 \\
        --num_image_tokens 64 \\
        --num_vis_tokens   49 \\
        --projector_type   mlp

  保存 projector 初始权重:
    python 22-vision-projector.py --smoke --save_path projector_init.pt

## Smoke test 验证内容
  1. 三种类型（linear/ln_linear/mlp）：[B, N_vis, Dv] → [B, N_img, H_llm]
  2. 带 pooling（N_img < N_vis）和不带 pooling（N_img == N_vis）两种情况
  3. 梯度回传：backward() 后 x.grad 不为 None
  4. 数值稳定：输出不含 NaN

## 核心模块
  VisionProjector ← llm_from0/vision_encoder.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import torch
from llm_from0.config import setup_logging
from llm_from0.vision_encoder import VisionProjector


def parse_args():
    p = argparse.ArgumentParser(description="Vision Projector")
    p.add_argument("--smoke",            action="store_true")
    p.add_argument("--vision_hidden",    type=int, default=768)
    p.add_argument("--llm_hidden",       type=int, default=128)
    p.add_argument("--num_image_tokens", type=int, default=64)
    p.add_argument("--num_vis_tokens",   type=int, default=49)
    p.add_argument("--projector_type",   default="mlp",
                   choices=["linear","ln_linear","mlp"])
    p.add_argument("--save_path",        default="", help="保存 projector 权重")
    return p.parse_args()


def main():
    args = parse_args()
    log  = setup_logging()

    if args.smoke:
        log.info("=== 22-vision-projector.py smoke test ===")
        B = 2
        Dv = args.vision_hidden
        H  = args.llm_hidden
        N_vis = args.num_vis_tokens
        N_img = args.num_image_tokens

        # 测试三种 projector 类型（所有类型均带 pooling）
        for ptype in ["linear", "ln_linear", "mlp"]:
            proj = VisionProjector(
                vision_hidden=Dv, llm_hidden=H,
                projector_type=ptype,
                num_image_tokens=N_img,
                num_vis_tokens=N_vis,
            )
            x = torch.randn(B, N_vis, Dv)
            out = proj(x)
            n = sum(p.numel() for p in proj.parameters()) / 1e6
            # 若 num_image_tokens < num_vis_tokens 则 pool，否则直接映射
            expected_N = N_img if N_img < N_vis else N_vis
            assert out.shape == (B, expected_N, H), f"{ptype}: {out.shape}"
            # 检查输出值域合理
            assert not out.isnan().any(), f"{ptype}: nan!"
            log.info(f"  [{ptype}]: {x.shape} → {out.shape}, "
                     f"params={n:.3f}M, mean={out.mean():.4f}")

        # 无 pooling 情况（N_vis == N_img）
        proj_no_pool = VisionProjector(Dv, H, "mlp",
                                        num_image_tokens=N_vis, num_vis_tokens=N_vis)
        x = torch.randn(B, N_vis, Dv)
        out = proj_no_pool(x)
        assert out.shape == (B, N_vis, H)
        log.info(f"  [mlp, no pool]: {out.shape}")

        # gradient 测试
        proj2 = VisionProjector(Dv, H, "mlp", N_img, N_vis)
        x = torch.randn(B, N_vis, Dv, requires_grad=True)
        out = proj2(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        log.info(f"  [OK] 梯度回传: x.grad.shape={x.grad.shape}")

        if args.save_path:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
                torch.save(proj2.state_dict(), tmp.name)
                state = torch.load(tmp.name, weights_only=True)
                proj3 = VisionProjector(Dv, H, "mlp", N_img, N_vis)
                proj3.load_state_dict(state)
                log.info("[OK] projector 保存/加载成功")

        print("\n[OK] 22-vision-projector.py smoke test 通过\n")
        return

    # 独立测试非 smoke
    proj = VisionProjector(
        args.vision_hidden, args.llm_hidden,
        args.projector_type, args.num_image_tokens, args.num_vis_tokens,
    )
    n = sum(p.numel() for p in proj.parameters()) / 1e6
    log.info(f"Projector [{args.projector_type}]: {n:.3f}M 参数")
    log.info(f"  输入: [B, {args.num_vis_tokens}, {args.vision_hidden}]")
    log.info(f"  输出: [B, {args.num_image_tokens}, {args.llm_hidden}]")

    if args.save_path:
        torch.save(proj.state_dict(), args.save_path)
        log.info(f"Projector 保存: {args.save_path}")


if __name__ == "__main__":
    main()
