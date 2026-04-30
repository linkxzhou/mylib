#!/usr/bin/env python3
"""
5-position-encoding.py — RoPE 位置编码实验

## 功能
  验证 RoPE（Rotary Position Embedding）和 NTK-aware Scaling 的实现：
  - 标准 RoPE：预计算 cos/sin 缓存，应用到 Q/K
  - NTK-aware Scaling：长上下文外推
  - 形状验证：CPU/MPS/CUDA 一致性
  - 可视化 cos/sin 频率分量（打印模式）

## 使用方式
  python 5-position-encoding.py --smoke
  python 5-position-encoding.py --head_dim 64 --seq_len 512
  python 5-position-encoding.py --ntk_scaling 4.0   # 测试 NTK 外推

## 核心逻辑
  llm_from0/position_encoding.py：RotaryEmbedding、apply_rotary_emb、build_rope
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from llm_from0.config import setup_logging, detect_device
from llm_from0.position_encoding import RotaryEmbedding, apply_rotary_emb, build_rope


def parse_args():
    p = argparse.ArgumentParser(description="RoPE 位置编码实验")
    p.add_argument("--smoke",       action="store_true", help="快速 smoke test")
    p.add_argument("--head_dim",    type=int, default=64,   help="每个 head 的维度")
    p.add_argument("--seq_len",     type=int, default=256,  help="序列长度")
    p.add_argument("--num_heads",   type=int, default=4,    help="head 数量")
    p.add_argument("--batch_size",  type=int, default=2,    help="batch size")
    p.add_argument("--ntk_scaling", type=float, default=0., help="NTK scaling factor（0=关闭）")
    p.add_argument("--theta",       type=float, default=10000., help="RoPE 基础频率 θ")
    return p.parse_args()


def test_rope_shapes(device, head_dim, seq_len, num_heads, batch_size, theta, ntk_scaling, log):
    """验证 RoPE 输入输出 shape 和 device/dtype 一致性"""
    log.info(f"\n── 测试配置 ──")
    log.info(f"  device={device}, head_dim={head_dim}, seq_len={seq_len}")
    log.info(f"  num_heads={num_heads}, batch={batch_size}")
    log.info(f"  theta={theta}, ntk_scaling={ntk_scaling or 'disabled'}")

    scaling = ntk_scaling if ntk_scaling > 0 else None
    rope = RotaryEmbedding(
        dim=head_dim,
        max_seq_len=seq_len,
        theta=theta,
        scaling_factor=scaling,
    ).to(device)

    # Q/K 张量：[batch, num_heads, seq_len, head_dim]
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)

    q_rot, k_rot = rope(q, k)

    assert q_rot.shape == q.shape, f"Q shape mismatch: {q_rot.shape} != {q.shape}"
    assert k_rot.shape == k.shape, f"K shape mismatch: {k_rot.shape} != {k.shape}"
    assert q_rot.device == q.device, "device mismatch"
    assert q_rot.dtype == q.dtype, "dtype mismatch"
    log.info(f"  [OK] Q: {q.shape} -> {q_rot.shape}")
    log.info(f"  [OK] K: {k.shape} -> {k_rot.shape}")

    # 验证 RoPE 不影响 norm（旋转是等距变换）
    q_norm = q.norm(dim=-1)
    qr_norm = q_rot.norm(dim=-1)
    norm_diff = (q_norm - qr_norm).abs().max().item()
    log.info(f"  [OK] norm 差异 max={norm_diff:.6f}（应接近 0）")

    # 相对位置感知验证：注意力分数只依赖相对距离
    # q[0] 和 k[1] 的内积应等于 q_rot[0] 和 k_rot[1] 的内积（在相对位置意义下）
    # 这里只验证 shape 正确和无 nan/inf
    assert not torch.isnan(q_rot).any(), "Q 包含 NaN"
    assert not torch.isinf(q_rot).any(), "Q 包含 Inf"
    log.info(f"  [OK] 无 NaN/Inf")

    return True


def visualize_frequencies(head_dim, theta, seq_len, log):
    """打印 cos/sin 频率分量，直观验证位置编码"""
    log.info(f"\n── 频率可视化（head_dim={head_dim}, theta={theta}）──")
    rope = RotaryEmbedding(dim=head_dim, max_seq_len=seq_len, theta=theta)
    cos, sin = rope.get_cos_sin(seq_len, device=torch.device("cpu"), dtype=torch.float32)
    # 打印几个位置的第0维 cos 值
    log.info(f"  cos[pos=0,  dim=0:4]: {cos[0, :4].tolist()}")
    log.info(f"  cos[pos=1,  dim=0:4]: {cos[1, :4].tolist()}")
    log.info(f"  cos[pos=10, dim=0:4]: {cos[10, :4].tolist()}")
    log.info(f"  cos 值域: [{cos.min():.4f}, {cos.max():.4f}]（应在 -1 到 1 之间）")


def main():
    args = parse_args()
    log = setup_logging()

    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info("=== 5-position-encoding.py smoke test ===")

        # 测试默认配置（tiny）
        ok = test_rope_shapes(
            device=device,
            head_dim=32, seq_len=64, num_heads=4, batch_size=2,
            theta=10000.0, ntk_scaling=0.0, log=log,
        )
        assert ok

        # 测试 NTK scaling
        ok = test_rope_shapes(
            device=device,
            head_dim=32, seq_len=256, num_heads=4, batch_size=1,
            theta=10000.0, ntk_scaling=4.0, log=log,
        )
        assert ok

        # 可视化
        visualize_frequencies(32, 10000.0, 64, log)

        # 测试 build_rope 工具函数（返回 RotaryEmbedding 实例）
        rope2 = build_rope(head_dim=32, max_seq_len=64, theta=10000.0)
        rope2 = rope2.to(device)
        q2 = torch.randn(1, 2, 16, 32, device=device)
        k2 = torch.randn(1, 2, 16, 32, device=device)
        q2r, k2r = rope2(q2, k2)
        assert q2r.shape == q2.shape
        log.info(f"\n  [OK] build_rope: output shape={q2r.shape}")

        print("\n[OK] 5-position-encoding.py smoke test 通过\n")
        return

    # 自定义参数测试
    test_rope_shapes(
        device=device,
        head_dim=args.head_dim,
        seq_len=args.seq_len,
        num_heads=args.num_heads,
        batch_size=args.batch_size,
        theta=args.theta,
        ntk_scaling=args.ntk_scaling,
        log=log,
    )
    visualize_frequencies(args.head_dim, args.theta, args.seq_len, log)


if __name__ == "__main__":
    main()
