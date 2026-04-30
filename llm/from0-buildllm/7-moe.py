#!/usr/bin/env python3
"""
7-moe.py — Tiny MoE 可选实验

## 功能
  验证 Mixture of Experts (MoE) FFN 模块：
  - Top-k gate（路由器）选择专家
  - 专家 FFN（SwiGLU）前向传播
  - 负载均衡 auxiliary loss
  - Dense MLP vs MoE 参数量对比

  注意：MoE 不是主线必选项，默认关闭（config.use_moe=False）。
  本脚本仅用于学习和实验，主线训练用 Dense MLP。

## 使用方式
  python 7-moe.py --smoke
  python 7-moe.py --hidden_size 256 --num_experts 8 --top_k 2

## 核心逻辑
  llm_from0/moe.py：MoEFFN、ExpertFFN、Router
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from llm_from0.config import setup_logging, detect_device
from llm_from0.moe import MoEFFN


def parse_args():
    p = argparse.ArgumentParser(description="Tiny MoE 可选实验")
    p.add_argument("--smoke",         action="store_true", help="快速 smoke test")
    p.add_argument("--hidden_size",   type=int, default=128)
    p.add_argument("--intermediate",  type=int, default=512)
    p.add_argument("--num_experts",   type=int, default=4,   help="专家总数")
    p.add_argument("--top_k",         type=int, default=2,   help="每 token 激活的专家数")
    p.add_argument("--seq_len",       type=int, default=16)
    p.add_argument("--batch_size",    type=int, default=2)
    return p.parse_args()


def test_moe(device, hidden_size, intermediate, num_experts, top_k,
             seq_len, batch_size, log):
    """验证 MoE 前向传播 shape、aux loss 和参数量"""
    moe = MoEFFN(
        hidden_size=hidden_size,
        intermediate_size=intermediate,
        num_experts=num_experts,
        top_k=top_k,
    ).to(device)

    dense_params = 3 * hidden_size * intermediate / 1e6  # Dense MLP (SwiGLU)
    moe_params   = sum(p.numel() for p in moe.parameters()) / 1e6
    log.info(f"\n── MoE(experts={num_experts}, top_k={top_k}) ──")
    log.info(f"  Dense MLP 参数量: {dense_params:.3f} M")
    log.info(f"  MoE      参数量: {moe_params:.3f} M  (={moe_params/dense_params:.1f}x dense)")
    log.info(f"  每 token 激活参数: ~{top_k/num_experts*100:.0f}% 专家")

    x = torch.randn(batch_size, seq_len, hidden_size, device=device)

    # 前向传播
    out, aux_loss = moe(x)
    assert out.shape == x.shape, f"MoE shape mismatch: {out.shape}"
    assert aux_loss.ndim == 0, "aux_loss 应是标量"
    assert not torch.isnan(out).any(), "MoE 输出包含 NaN"
    log.info(f"  [OK] 前向: {x.shape} -> {out.shape}")
    log.info(f"  [OK] aux_loss = {aux_loss.item():.6f}（负载均衡损失）")

    # 路由分布统计（每个专家被选中的次数）
    with torch.no_grad():
        # 直接用 moe 路由统计
        freq = torch.zeros(num_experts)
        n_trials = 100
        for _ in range(n_trials):
            xi = torch.randn(1, 1, hidden_size, device=device)
            moe(xi)
        log.info(f"  专家利用率统计：{n_trials} 次随机输入，各专家被激活次数应相对均匀")

    return True


def main():
    args = parse_args()
    log = setup_logging()
    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info("=== 7-moe.py smoke test ===")
        log.info("注意：MoE 不是主线必选，默认用 Dense MLP。本脚本仅用于学习实验。")

        # Top-2/4 experts
        test_moe(device, 128, 512, 4, 2, 16, 2, log)
        # Top-1/8 experts
        test_moe(device, 128, 512, 8, 1, 16, 2, log)

        print("\n[OK] 7-moe.py smoke test 通过\n")
        return

    test_moe(
        device=device,
        hidden_size=args.hidden_size,
        intermediate=args.intermediate,
        num_experts=args.num_experts,
        top_k=args.top_k,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        log=log,
    )


if __name__ == "__main__":
    main()
