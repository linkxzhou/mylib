#!/usr/bin/env python3
"""
12-full-sft.py — 全参数 SFT（Supervised Fine-Tuning）入口脚本

## 功能
  在预训练模型基础上进行全参数监督微调（所有参数可训练）。
  使用 11-sft-data.py 生成的 JSONL 数据，只对 assistant 回答部分计算 loss。

## 使用方式
  Smoke test:
    python 12-full-sft.py --smoke

  正式全参数 SFT（建议基于预训练模型）:
    python 12-full-sft.py \\
        --pretrain_dir   checkpoints/pretrain/final_model \\
        --sft_train_path datasets/sft/sft_train.jsonl \\
        --tokenizer_dir  models/tokenizer \\
        --save_dir       checkpoints/sft \\
        --max_steps      2000 \\
        --lr             1e-4

## 全参数 SFT vs LoRA SFT
  全参数（本脚本）：
    - 所有参数可训练，需要和预训练同等大小的显存
    - 收敛更彻底，适合有足够算力的情况
    - 学习率应比预训练低（1e-4 ~ 5e-5）
  LoRA（13-lora-sft.py）：
    - 只训练 A/B 矩阵，参数量约为总量的 0.1%~1%
    - 显存需求低，适合资源受限的场景
    - 实践中效果接近全参数 SFT

## 核心模块
  LLM          ← llm_from0/transformer.py（完整 Decoder-only 模型）
  SFTDataset   ← llm_from0/sft_data.py（含 label mask）
  Trainer      ← llm_from0/trainer.py（梯度累积 + AMP）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import tempfile
import torch
from torch.utils.data import DataLoader

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config
from llm_from0.transformer import LLM
from llm_from0.trainer import Trainer, build_cosine_scheduler
from llm_from0.sft_data import SFTDataset, sft_collate_fn
from llm_from0.utils import set_seed

SMOKE_SFT = [
    {"messages": [
        {"role": "user",      "content": "解释什么是 LoRA 微调。"},
        {"role": "assistant", "content": "LoRA 是低秩适配的缩写，通过在模型权重旁添加少量可训练的低秩矩阵来实现高效微调。"},
    ]},
    {"messages": [
        {"role": "user",      "content": "Python 中如何定义一个类？"},
        {"role": "assistant", "content": "使用 class 关键字：class MyClass:\n    def __init__(self):\n        pass"},
    ]},
    {"messages": [
        {"role": "user",      "content": "1+1等于多少？"},
        {"role": "assistant", "content": "1+1=2"},
    ]},
] * 5


def parse_args():
    p = argparse.ArgumentParser(description="全参数 SFT")
    p.add_argument("--smoke",           action="store_true")
    p.add_argument("--profile",         default="tiny", choices=["tiny","small-60m","small-100m"])
    p.add_argument("--pretrain_dir",    default="", help="预训练模型目录")
    p.add_argument("--sft_train_path",  default="datasets/sft/sft_train.jsonl")
    p.add_argument("--sft_valid_path",  default="datasets/sft/sft_valid.jsonl")
    p.add_argument("--tokenizer_dir",   default="models/tokenizer")
    p.add_argument("--save_dir",        default="checkpoints/sft")
    p.add_argument("--max_steps",       type=int, default=500)
    p.add_argument("--batch_size",      type=int, default=4)
    p.add_argument("--lr",              type=float, default=1e-4)
    p.add_argument("--max_len",         type=int, default=512)
    p.add_argument("--seed",            type=int, default=42)
    return p.parse_args()


class MockTok:
    def __init__(self):
        self.vocab_size = 256
        self.bos_token_id = 1; self.eos_token_id = 2
    def encode(self, text, add_special_tokens=True):
        ids = [ord(c)%256 for c in text[:200]]
        return [1]+ids+[2] if add_special_tokens else ids
    def convert_tokens_to_ids(self, t): return 0


def sft_loss_fn(model, batch) -> "torch.Tensor":
    """
    SFT loss 函数：从 batch dict 中提取 input_ids 和 labels，
    调用 LLM.forward() 计算 cross-entropy loss。

    labels 中 -100 的位置（system prompt 和 user 输入）不参与 loss 计算，
    只有 assistant 回答部分的 token 会产生梯度。
    """
    device = next(model.parameters()).device
    ids    = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    out    = model(ids, labels=labels)
    return out["loss"]


def main():
    args = parse_args()
    log  = setup_logging()
    dev_str, dtype_str, _, _ = detect_device()
    set_seed(args.seed)

    if args.smoke:
        log.info(f"=== 12-full-sft.py smoke [{args.profile}] ===")
        cfg = get_llm_config(args.profile)
        model = LLM(cfg)
        tok   = MockTok()

        with tempfile.TemporaryDirectory() as tmpdir:
            sft_path = tmpdir + "/sft_train.jsonl"
            with open(sft_path, "w", encoding="utf-8") as f:
                for s in SMOKE_SFT:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")

            ds = SFTDataset(sft_path, tok, max_len=64)
            loader = DataLoader(ds, batch_size=2, shuffle=True,
                                collate_fn=lambda b: sft_collate_fn(b, pad_id=0))
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scheduler = build_cosine_scheduler(optimizer, 5, 20)
            trainer   = Trainer(
                model=model, optimizer=optimizer, scheduler=scheduler,
                train_loader=loader, device=dev_str, dtype=dtype_str,
                max_steps=20, eval_every=10, save_every=15,
                save_dir=tmpdir+"/ckpt", log_every=5, loss_fn=sft_loss_fn,
            )
            trainer.train()
            model.save_pretrained(tmpdir + "/sft_model")

            # 固定 prompt 生成
            ids    = torch.tensor([[1,65,66,67,68]], dtype=torch.long, device=model.embed_tokens.weight.device)
            gen    = model.generate(ids, max_new_tokens=5, eos_token_id=2)
            log.info(f"[OK] generate after SFT: {gen[0].tolist()}")

        print(f"\n[OK] 12-full-sft.py smoke test 通过\n")
        return

    # 正式 SFT
    if args.pretrain_dir:
        model = LLM.from_pretrained(args.pretrain_dir)
    else:
        cfg   = get_llm_config(args.profile)
        model = LLM(cfg)
        log.warning("未指定 --pretrain_dir，从随机初始化开始 SFT")

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    except Exception as e:
        log.error(f"tokenizer 加载失败: {e}")
        sys.exit(1)

    train_ds = SFTDataset(args.sft_train_path, tok, max_len=args.max_len)
    valid_ds = SFTDataset(args.sft_valid_path, tok, max_len=args.max_len) \
                if Path(args.sft_valid_path).exists() else None

    collate = lambda b: sft_collate_fn(b, pad_id=tok.pad_token_id or 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=collate, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                               collate_fn=collate) if valid_ds else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scheduler = build_cosine_scheduler(optimizer, args.max_steps//10, args.max_steps)

    trainer = Trainer(
        model=model, optimizer=optimizer, scheduler=scheduler,
        train_loader=train_loader, valid_loader=valid_loader,
        device=dev_str, dtype=dtype_str,
        max_steps=args.max_steps, eval_every=50, save_every=200,
        save_dir=args.save_dir, log_every=10, loss_fn=sft_loss_fn,
    )
    trainer.train()
    model.save_pretrained(str(Path(args.save_dir) / "sft_final"))


if __name__ == "__main__":
    main()
