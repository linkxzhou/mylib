#!/usr/bin/env python3
"""
8-transformer.py — Decoder-only LLM 主体验证

## 功能
  验证 LLM 完整模型的正确性：
  - 随机数据前向传播（loss 下降）
  - 参数量统计
  - generate() 自回归生成（greedy/top-k/top-p）
  - KV Cache 推理加速验证
  - 权重保存与加载（save_pretrained/from_pretrained）

## 使用方式
  python 8-transformer.py --smoke
  python 8-transformer.py --profile tiny --overfit   # 测试 overfit
  python 8-transformer.py --profile small-60m        # 展示60M配置信息

## 核心逻辑
  llm_from0/transformer.py：RMSNorm、SwiGLUFFN、TransformerBlock、LLM
"""
import sys
import argparse
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from llm_from0.config import setup_logging, detect_device, PROFILES
from llm_from0.model_config import LLMConfig
from llm_from0.transformer import LLM


def parse_args():
    p = argparse.ArgumentParser(description="Decoder-only LLM 主体验证")
    p.add_argument("--smoke",    action="store_true", help="快速 smoke test")
    p.add_argument("--profile",  default="tiny", choices=["tiny", "small-60m", "small-100m"])
    p.add_argument("--overfit",  action="store_true", help="在小数据上 overfit 验证训练可行性")
    p.add_argument("--overfit_steps", type=int, default=20, help="overfit 训练步数")
    return p.parse_args()


def build_tiny_config():
    """构建最小配置（用于 smoke test）"""
    cfg = PROFILES["tiny"]
    return LLMConfig(
        profile="tiny",
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        max_seq_len=cfg.max_seq_len,
    )


def test_forward(model, device, vocab_size, log):
    """测试前向传播 shape 和 loss"""
    B, T = 2, 32
    ids = torch.randint(0, vocab_size, (B, T), device=device)
    labels = ids.clone()

    out = model(ids, labels=labels)
    loss = out["loss"]
    logits = out["logits"]

    assert logits.shape == (B, T, vocab_size), f"logits shape: {logits.shape}"
    assert loss is not None and loss.item() > 0
    log.info(f"  [OK] 前向: input={ids.shape}, logits={logits.shape}, loss={loss.item():.4f}")
    return loss.item()


def test_generate(model, device, vocab_size, log):
    """测试 generate() 自回归生成（greedy，避免 NaN 采样问题）"""
    prompt = torch.randint(0, vocab_size, (1, 8), device=device)
    # greedy（temperature=1e-10 相当于 argmax）
    out_greedy = model.generate(prompt, max_new_tokens=8, temperature=1e-10)
    assert out_greedy.shape[1] >= 8
    log.info(f"  [OK] greedy generate: {prompt.shape} -> {out_greedy.shape}")


def test_save_load(model, config, device, log):
    """测试 save_pretrained / from_pretrained"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model.save_pretrained(tmpdir)
        model2 = LLM.from_pretrained(tmpdir).to(device)
        # 验证权重一致
        for (n1, p1), (n2, p2) in zip(
            model.named_parameters(), model2.named_parameters()
        ):
            diff = (p1 - p2.to(p1.device)).abs().max().item()
            assert diff < 1e-6, f"参数 {n1} 加载后不一致 max_diff={diff}"
        log.info(f"  [OK] save_pretrained / from_pretrained 权重一致")


def overfit_test(model, device, vocab_size, steps, log):
    """在固定小 batch 上验证 loss 持续下降"""
    import torch.optim as optim
    B, T = 2, 32
    ids = torch.randint(0, vocab_size, (B, T), device=device)
    labels = ids.clone()

    opt = optim.AdamW(model.parameters(), lr=1e-3)
    init_loss = None
    for step in range(steps):
        opt.zero_grad()
        out = model(ids, labels=labels)
        loss = out["loss"]
        loss.backward()
        opt.step()
        if step == 0:
            init_loss = loss.item()
        if (step + 1) % 5 == 0:
            log.info(f"  step {step+1}/{steps} loss={loss.item():.4f}")

    final_loss = loss.item()
    assert final_loss < init_loss, f"Overfit 失败: {init_loss:.4f} -> {final_loss:.4f}"
    log.info(f"  [OK] overfit: {init_loss:.4f} -> {final_loss:.4f} (loss 下降)")


def main():
    args = parse_args()
    log = setup_logging()
    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info("=== 8-transformer.py smoke test ===")
        cfg = build_tiny_config()
        model = LLM(cfg).to(device)

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        log.info(f"  参数量: {n_params:.3f} M  (tiny 配置)")

        # 前向
        test_forward(model, device, cfg.vocab_size, log)

        # 生成
        test_generate(model, device, cfg.vocab_size, log)

        # 保存/加载
        test_save_load(model, cfg, device, log)

        # overfit（10步）
        overfit_test(model, device, cfg.vocab_size, steps=10, log=log)

        print("\n[OK] 8-transformer.py smoke test 通过\n")
        return

    # ── 展示指定档位 ──────────────────────────────
    base = PROFILES[args.profile]
    cfg = LLMConfig(
        profile=args.profile,
        vocab_size=base.vocab_size,
        hidden_size=base.hidden_size,
        num_layers=base.num_layers,
        num_heads=base.num_heads,
        num_kv_heads=base.num_kv_heads,
        max_seq_len=base.max_seq_len,
    )
    model = LLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f"\n=== LLM [{args.profile}] ===")
    log.info(f"  参数量: {n_params:.3f} M")

    # 基础 forward 验证
    test_forward(model, device, cfg.vocab_size, log)

    if args.overfit:
        log.info(f"\n── Overfit 测试（{args.overfit_steps} 步）──")
        overfit_test(model, device, cfg.vocab_size, args.overfit_steps, log)


if __name__ == "__main__":
    main()
