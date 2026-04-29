#!/usr/bin/env python3
"""
10-pretrain.py — LLM 预训练主循环（Decoder-only Transformer）

## 功能
  加载 9-pretrain-data.py 生成的 train.bin/valid.bin，
  训练 Decoder-only LLM（next-token prediction），
  支持多种模型规模和断点续训。

## 使用方式
  Smoke test（使用随机 token 数据，验证训练流程）:
    python 10-pretrain.py --smoke
    python 10-pretrain.py --smoke --profile small-100m

  正式预训练:
    python 10-pretrain.py \\
        --data_dir   datasets/pretrain \\
        --save_dir   checkpoints/pretrain \\
        --profile    small-100m \\
        --max_steps  100000 \\
        --batch_size 16 \\
        --grad_accum 4

  断点续训:
    python 10-pretrain.py --resume checkpoints/pretrain/step_5000.pt ...

## 模型规模（--profile）
  tiny:       约 0.5M 参数（hidden=128, 2层, 用于调试）
  small-60m:  约 60M 参数
  small-100m: 约 100M 参数（本项目训练目标）

## 训练配置
  - 优化器：AdamW（betas=(0.9, 0.95)，weight_decay=0.1）
  - 学习率：cosine warmup schedule
  - 梯度裁剪：max_norm=1.0
  - 支持 AMP（CUDA float16/bfloat16 自动混合精度）
  - MPS（Apple Silicon）：float32 自动回退

## 核心模块
  LLM          ← llm_from0/transformer.py
  PretrainDataset ← llm_from0/pretrain_data.py
  Trainer      ← llm_from0/trainer.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import tempfile
import numpy as np
import torch
from torch.utils.data import DataLoader

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config
from llm_from0.transformer import LLM
from llm_from0.trainer import Trainer, build_cosine_scheduler
from llm_from0.pretrain_data import PretrainDataset
from llm_from0.utils import save_tokens_bin


def parse_args():
    p = argparse.ArgumentParser(description="LLM 预训练")
    p.add_argument("--smoke",        action="store_true", help="smoke test（随机数据，验证流程）")
    p.add_argument("--profile",      default="tiny", choices=["tiny","small-60m","small-100m"],
                   help="模型规模：tiny(调试) / small-60m / small-100m(目标)")
    p.add_argument("--data_dir",     default="datasets/pretrain",
                   help="数据目录（含 train.bin/valid.bin，由 9-pretrain-data.py 生成）")
    p.add_argument("--save_dir",     default="checkpoints/pretrain", help="checkpoint 保存目录")
    p.add_argument("--resume",       default="", help="断点续训 checkpoint 路径")
    p.add_argument("--max_steps",    type=int, default=1000, help="最大训练步数")
    p.add_argument("--batch_size",   type=int, default=0,   help="0=自动推荐（根据设备）")
    p.add_argument("--grad_accum",   type=int, default=1,   help="梯度累积步数（等效大 batch）")
    p.add_argument("--lr",           type=float, default=3e-4, help="峰值学习率")
    p.add_argument("--warmup_steps", type=int, default=100, help="学习率 warmup 步数")
    p.add_argument("--weight_decay", type=float, default=0.1, help="AdamW weight decay")
    p.add_argument("--eval_every",   type=int, default=100, help="每隔 N 步验证一次")
    p.add_argument("--save_every",   type=int, default=500, help="每隔 N 步保存 checkpoint")
    p.add_argument("--log_every",    type=int, default=10,  help="每隔 N 步打印日志")
    p.add_argument("--num_workers",  type=int, default=0,   help="DataLoader 工作进程数")
    p.add_argument("--seed",         type=int, default=42,  help="随机种子")
    return p.parse_args()


def make_smoke_data(tmpdir: str, cfg) -> str:
    """
    生成 smoke test 用的随机 token 二进制文件。

    使用随机 token id（均匀分布在 [3, vocab_size)，避开特殊 token 0/1/2）
    生成 200 个 block 的训练集和 20 个 block 的验证集。

    参数:
        tmpdir: 临时目录路径
        cfg:    LLMConfig（用于获取 vocab_size 和 max_seq_len）

    返回:
        tmpdir: 数据文件所在目录
    """
    V  = cfg.vocab_size   # 词表大小
    bs = cfg.max_seq_len  # 每个 block 的 token 数（= 序列长度）
    n  = bs * 200         # 训练集总 token 数
    # 生成随机 token id（uint16 格式，与正式数据相同）
    arr = np.random.randint(3, V, size=n, dtype=np.uint16)
    save_tokens_bin(arr,         tmpdir + "/train.bin", seq_len=bs)
    save_tokens_bin(arr[:bs*20], tmpdir + "/valid.bin", seq_len=bs)
    return tmpdir


def pretrain_loss_fn(model, batch) -> "torch.Tensor":
    """
    预训练 loss 函数：计算 next-token prediction 的 cross-entropy loss。

    PretrainDataset 的每个 batch 是 (x, y) 元组，其中 y = x 右移一位。
    该函数将 (x, y) 传入 LLM.forward()，y 作为 labels 计算 loss。

    参数:
        model: LLM 模型
        batch: (x, y) 元组，x/y 均为 [B, T] long tensor

    返回:
        loss: scalar tensor
    """
    x, y = batch
    device = next(model.parameters()).device
    x = x.to(device)
    y = y.to(device)
    out = model(x, labels=y)
    return out["loss"]


def main():
    args = parse_args()
    log = setup_logging()
    dev_str, dtype_str, rec_bs, nw = detect_device()
    device = dev_str

    from llm_from0.utils import set_seed
    set_seed(args.seed)

    cfg = get_llm_config(args.profile)

    if args.smoke:
        log.info(f"=== smoke test [{args.profile}] ===")
        with tempfile.TemporaryDirectory() as tmpdir:
            make_smoke_data(tmpdir, cfg)
            _run(args, cfg, tmpdir, tmpdir + "/ckpt", device, dtype_str, log,
                 max_steps=30, eval_every=10, save_every=20, log_every=5,
                 batch_size=2, grad_accum=1)
        print(f"\n[OK] 10-pretrain.py smoke test [{args.profile}] 通过\n")
        return

    _run(
        args, cfg, args.data_dir, args.save_dir, device, dtype_str, log,
        max_steps    = args.max_steps,
        eval_every   = args.eval_every,
        save_every   = args.save_every,
        log_every    = args.log_every,
        batch_size   = args.batch_size or rec_bs,
        grad_accum   = args.grad_accum,
    )
    print(f"\n[OK] 预训练完成，模型保存于 {args.save_dir}\n")


def _run(args, cfg, data_dir, save_dir, device, dtype_str, log,
         max_steps, eval_every, save_every, log_every, batch_size, grad_accum):
    block_size = cfg.max_seq_len

    train_ds = PretrainDataset(str(Path(data_dir) / "train.bin"), block_size)
    valid_ds = PretrainDataset(str(Path(data_dir) / "valid.bin"), block_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=0, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False,
                               num_workers=0, drop_last=False)

    model = LLM(cfg)
    log.info(f"模型参数: {model.count_params()}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr if hasattr(args, 'lr') else 3e-4,
        weight_decay=args.weight_decay if hasattr(args, 'weight_decay') else 0.1,
        betas=(0.9, 0.95),
    )
    scheduler = build_cosine_scheduler(optimizer, warmup_steps=min(100, max_steps//10),
                                        max_steps=max_steps)

    trainer = Trainer(
        model        = model,
        optimizer    = optimizer,
        scheduler    = scheduler,
        train_loader = train_loader,
        valid_loader = valid_loader,
        device       = device,
        dtype        = dtype_str,
        grad_accum   = grad_accum,
        max_steps    = max_steps,
        eval_every   = eval_every,
        save_every   = save_every,
        save_dir     = save_dir,
        log_every    = log_every,
        loss_fn      = pretrain_loss_fn,
    )

    if hasattr(args, 'resume') and args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()

    # 保存最终模型（HF 格式）
    model.save_pretrained(str(Path(save_dir) / "final_model"))
    log.info(f"模型保存: {save_dir}/final_model")


if __name__ == "__main__":
    main()
