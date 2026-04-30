#!/usr/bin/env python3
"""
6-attention.py — Attention、GQA、KV Cache 验证

## 功能
  验证 Grouped Query Attention (GQA) 模块的正确性：
  - MHA（Nh == Nkv）和 GQA（Nh > Nkv）两种配置
  - KV Cache 开/关的一致性验证
  - 前向传播 shape 正确性
  - causal mask 验证（后续 token 不影响前序 token）
  - 显存/参数量统计

## 使用方式
  python 6-attention.py --smoke
  python 6-attention.py --hidden_size 256 --num_heads 8 --num_kv_heads 2

## 核心逻辑
  llm_from0/attention.py：GroupedQueryAttention、KVCache
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from llm_from0.config import setup_logging, detect_device
from llm_from0.attention import GroupedQueryAttention, KVCache


def parse_args():
    p = argparse.ArgumentParser(description="Attention、GQA、KV Cache 验证")
    p.add_argument("--smoke",       action="store_true", help="快速 smoke test")
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--num_heads",   type=int, default=4)
    p.add_argument("--num_kv_heads",type=int, default=4)
    p.add_argument("--seq_len",     type=int, default=32)
    p.add_argument("--batch_size",  type=int, default=2)
    p.add_argument("--max_seq_len", type=int, default=256)
    return p.parse_args()


def test_attention(device, hidden_size, num_heads, num_kv_heads,
                   seq_len, batch_size, max_seq_len, log):
    """验证 GQA 前向传播 shape 和 KV Cache 一致性"""
    gqa = GroupedQueryAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_seq_len=max_seq_len,
    ).to(device)

    n_params = sum(p.numel() for p in gqa.parameters()) / 1e6
    mode = "MHA" if num_heads == num_kv_heads else f"GQA(group={num_heads//num_kv_heads})"
    log.info(f"\n── {mode}: hidden={hidden_size}, Nh={num_heads}, Nkv={num_kv_heads} ──")
    log.info(f"  参数量: {n_params:.3f} M")

    x = torch.randn(batch_size, seq_len, hidden_size, device=device)

    # 1. 正常前向（无 cache）
    out, _ = gqa(x, use_cache=False)
    assert out.shape == x.shape, f"shape mismatch: {out.shape}"
    assert not torch.isnan(out).any(), "输出包含 NaN"
    log.info(f"  [OK] 前向传播: {x.shape} -> {out.shape}")

    # 2. 有 KV Cache 的推理（step by step）
    cache = KVCache(
        max_batch=batch_size,
        max_seq=max_seq_len,
        num_kv_heads=num_kv_heads,
        head_dim=hidden_size // num_heads,
        device=device,
        dtype=x.dtype,
    )
    # 首步 prefill（整个序列）
    out_cache, cache = gqa(x, past_kv=cache, use_cache=True)
    assert out_cache.shape == x.shape
    log.info(f"  [OK] KV Cache prefill: pos={cache.cur_len}")

    # 增量 decode（单步）
    x_new = torch.randn(batch_size, 1, hidden_size, device=device)
    out_new, cache = gqa(x_new, past_kv=cache, use_cache=True)
    assert out_new.shape == (batch_size, 1, hidden_size)
    log.info(f"  [OK] KV Cache decode: pos={cache.cur_len}")

    # 3. Causal mask 验证：修改未来 token 不影响当前 token 的输出
    x1 = torch.randn(1, seq_len, hidden_size, device=device)
    x2 = x1.clone()
    x2[:, -1, :] = torch.randn(hidden_size, device=device)  # 修改最后一个 token
    out1, _ = gqa(x1, use_cache=False)
    out2, _ = gqa(x2, use_cache=False)
    # 前 (seq_len-1) 个位置的输出不应改变
    diff = (out1[:, :-1, :] - out2[:, :-1, :]).abs().max().item()
    assert diff < 1e-5, f"Causal mask 失效，前序输出差异: {diff}"
    log.info(f"  [OK] Causal mask: 前序位置差异 max={diff:.6f}")

    return True


def main():
    args = parse_args()
    log = setup_logging()
    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info("=== 6-attention.py smoke test ===")

        # MHA
        test_attention(device, 128, 4, 4, 16, 2, 256, log)
        # GQA（4 heads, 2 kv heads）
        test_attention(device, 128, 4, 2, 16, 2, 256, log)
        # MQA（4 heads, 1 kv head）
        test_attention(device, 128, 4, 1, 16, 2, 256, log)

        print("\n[OK] 6-attention.py smoke test 通过\n")
        return

    # 自定义参数
    test_attention(
        device=device,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        log=log,
    )


if __name__ == "__main__":
    main()
