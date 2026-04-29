#!/usr/bin/env python3
"""
13-lora-sft.py — LoRA 参数高效微调（PEFT）入口脚本

## 功能
  使用 LoRA（Low-Rank Adaptation）对 LLM 进行高效 SFT。
  只训练 A/B 两个低秩矩阵，其余参数冻结。
  支持训练后合并 LoRA 权重（merge_weights），得到无开销的标准模型。

## 使用方式
  Smoke test:
    python 13-lora-sft.py --smoke

  正式 LoRA SFT:
    python 13-lora-sft.py \\
        --base_model_dir checkpoints/pretrain/final_model \\
        --sft_train_path datasets/sft/sft_train.jsonl \\
        --tokenizer_dir  models/tokenizer \\
        --save_dir       checkpoints/lora \\
        --lora_r         8 \\
        --lora_alpha     16 \\
        --max_steps      2000 \\
        --lr             2e-4

  训练后合并权重:
    python 13-lora-sft.py ... --merge_weights

## LoRA 参数说明
  --lora_r:        低秩维度（4~64，推荐 8~16）
  --lora_alpha:    缩放系数（通常 = 2×r 或 = r）
  --lora_dropout:  lora_A 前的 Dropout（防止过拟合）
  --target_modules: 注入目标层名关键词（默认注入 q/k/v/o_proj 等所有 Linear）

## 输出文件
  checkpoints/lora/
    lora_adapter.pt    ← 只含 lora_A/lora_B 参数（极小文件，通常 < 10MB）
    merged_model/      ← 合并后的完整模型（仅 --merge_weights 时生成）

## 核心模块
  inject_lora()       ← llm_from0/lora.py（注入 LoRALinear）
  freeze_base_model() ← 冻结非 LoRA 参数
  save_lora_adapter() ← 只保存 lora_A/lora_B
  merge_lora_weights()← 将增量合并进原始权重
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
from llm_from0.lora import inject_lora, freeze_base_model, count_lora_params, \
                           merge_lora_weights, save_lora_adapter
from llm_from0.trainer import Trainer, build_cosine_scheduler
from llm_from0.sft_data import SFTDataset, sft_collate_fn
from llm_from0.utils import set_seed

SMOKE_SFT = [
    {"messages": [{"role":"user","content":"什么是梯度下降？"},
                  {"role":"assistant","content":"梯度下降是一种迭代优化算法，通过计算损失函数相对于参数的梯度，并沿梯度反方向更新参数来最小化损失。"}]},
    {"messages": [{"role":"user","content":"解释 Attention 机制。"},
                  {"role":"assistant","content":"注意力机制允许模型在处理序列时动态关注不同位置的信息，通过 Q、K、V 矩阵计算加权求和。"}]},
] * 5


def parse_args():
    p = argparse.ArgumentParser(description="LoRA SFT 微调")
    p.add_argument("--smoke",         action="store_true")
    p.add_argument("--profile",       default="tiny", choices=["tiny","small-60m","small-100m"])
    p.add_argument("--base_model_dir",default="", help="基础模型目录（可选）")
    p.add_argument("--sft_train_path",default="datasets/sft/sft_train.jsonl")
    p.add_argument("--sft_valid_path",default="datasets/sft/sft_valid.jsonl")
    p.add_argument("--tokenizer_dir", default="models/tokenizer")
    p.add_argument("--save_dir",      default="checkpoints/lora")
    p.add_argument("--lora_r",        type=int,   default=8)
    p.add_argument("--lora_alpha",    type=int,   default=16)
    p.add_argument("--lora_dropout",  type=float, default=0.05)
    p.add_argument("--target_modules",nargs="+",  default=None,
                   help="LoRA 目标模块名关键词，默认自动选择")
    p.add_argument("--max_steps",     type=int,   default=500)
    p.add_argument("--lr",            type=float, default=2e-4)
    p.add_argument("--batch_size",    type=int,   default=4)
    p.add_argument("--max_len",       type=int,   default=512)
    p.add_argument("--merge_weights", action="store_true", help="训练后合并 LoRA 权重")
    p.add_argument("--seed",          type=int,   default=42)
    return p.parse_args()


class MockTok:
    vocab_size=256; bos_token_id=1; eos_token_id=2
    def encode(self, text, add_special_tokens=True):
        ids = [ord(c)%256 for c in text[:200]]
        return [1]+ids+[2] if add_special_tokens else ids
    def convert_tokens_to_ids(self, t): return 0


def lora_loss_fn(model, batch):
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
        log.info(f"=== 13-lora-sft.py smoke [{args.profile}] ===")
        cfg   = get_llm_config(args.profile)
        model = LLM(cfg)

        # 注入 LoRA
        model = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha,
                             dropout=args.lora_dropout, target_modules=args.target_modules)
        freeze_base_model(model)
        lora_params = count_lora_params(model)
        log.info(f"LoRA 参数: {lora_params}")
        assert lora_params["trainable_M"] < lora_params["total_M"]

        tok = MockTok()
        with tempfile.TemporaryDirectory() as tmpdir:
            sft_path = tmpdir + "/sft.jsonl"
            with open(sft_path, "w") as f:
                for s in SMOKE_SFT:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")

            ds     = SFTDataset(sft_path, tok, max_len=64)
            loader = DataLoader(ds, batch_size=2, shuffle=True,
                                collate_fn=lambda b: sft_collate_fn(b))
            opt    = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=2e-4)
            sch    = build_cosine_scheduler(opt, 3, 15)
            trainer= Trainer(model=model, optimizer=opt, scheduler=sch,
                             train_loader=loader, device=dev_str, dtype=dtype_str,
                             max_steps=15, eval_every=8, save_every=10,
                             save_dir=tmpdir+"/ckpt", log_every=5, loss_fn=lora_loss_fn)
            trainer.train()

            # 保存 adapter
            save_lora_adapter(model, tmpdir + "/adapter.pt")
            log.info("[OK] LoRA adapter 保存成功")

            # 合并权重
            if args.merge_weights:
                merged = merge_lora_weights(model)
                merged.save_pretrained(tmpdir + "/merged")
                log.info("[OK] 合并权重保存成功")

        print(f"\n[OK] 13-lora-sft.py smoke test 通过\n")
        return

    # 正式 LoRA SFT
    if args.base_model_dir:
        model = LLM.from_pretrained(args.base_model_dir)
    else:
        cfg   = get_llm_config(args.profile)
        model = LLM(cfg)

    model = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha,
                         dropout=args.lora_dropout, target_modules=args.target_modules)
    freeze_base_model(model)
    log.info(f"LoRA 参数比例: {count_lora_params(model)}")

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    except Exception as e:
        log.error(f"tokenizer 加载失败: {e}"); sys.exit(1)

    collate = lambda b: sft_collate_fn(b, pad_id=tok.pad_token_id or 0)
    train_ds = SFTDataset(args.sft_train_path, tok, max_len=args.max_len)
    loader   = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sch = build_cosine_scheduler(opt, args.max_steps//10, args.max_steps)
    trainer = Trainer(model=model, optimizer=opt, scheduler=sch, train_loader=loader,
                      device=dev_str, dtype=dtype_str, max_steps=args.max_steps,
                      eval_every=50, save_every=200, save_dir=args.save_dir,
                      log_every=10, loss_fn=lora_loss_fn)
    trainer.train()

    save_lora_adapter(model, str(Path(args.save_dir) / "lora_adapter.pt"))
    if args.merge_weights:
        merge_lora_weights(model)
        model.save_pretrained(str(Path(args.save_dir) / "merged_model"))


if __name__ == "__main__":
    main()
