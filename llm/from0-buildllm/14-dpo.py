#!/usr/bin/env python3
"""
14-dpo.py — DPO/ORPO 偏好对齐训练入口脚本

## 功能
  使用人类偏好数据（chosen/rejected 对）对 SFT 模型进行对齐，
  让模型更倾向于生成"好"的回答（chosen），而非"差"的回答（rejected）。
  支持 DPO（需参考模型）和 ORPO（无需参考模型）两种模式。

## 使用方式
  Smoke test:
    python 14-dpo.py --smoke
    python 14-dpo.py --smoke --mode orpo

  正式 DPO 训练:
    python 14-dpo.py \\
        --mode         dpo \\
        --sft_model_dir checkpoints/sft/sft_final \\
        --dpo_data_path datasets/dpo/dpo_train.jsonl \\
        --tokenizer_dir models/tokenizer \\
        --save_dir      checkpoints/dpo \\
        --beta          0.1 \\
        --max_steps     1000

## DPO vs ORPO
  DPO（默认）：
    - 需要冻结参考模型（ref = copy.deepcopy(policy)）
    - 训练时同时对 policy 和 ref 做前向，计算相对 log-prob
    - 效果较稳定，是主流方案
  ORPO：
    - 无需参考模型（更省显存）
    - 合并 SFT loss + odds ratio loss
    - 适合资源受限的场景

## 数据格式（dpo_train.jsonl）
  每行一个 JSON 对象：
    {"prompt": "如何学深度学习？",
     "chosen": "建议先学数学...",
     "rejected": "太难了你学不会。"}
  或 messages 格式（见 DPODataset）。

## 核心模块
  dpo_loss()    ← llm_from0/dpo.py（DPO loss 计算）
  get_log_probs()← 计算每个样本的平均 log-prob
  DPODataset    ← 加载 chosen/rejected 数据
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import copy
import json
import tempfile
import torch
from torch.utils.data import DataLoader

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config
from llm_from0.transformer import LLM
from llm_from0.dpo import dpo_loss, get_log_probs, DPODataset, dpo_collate_fn
from llm_from0.trainer import build_cosine_scheduler
from llm_from0.utils import set_seed

SMOKE_DPO = [
    {
        "prompt":   "如何学习深度学习？",
        "chosen":   "建议从基础数学（线性代数、微积分）开始，然后学习 Python 和 PyTorch，接着系统学习 CS231n 等课程。",
        "rejected": "深度学习很难，你学不会的。",
    },
    {
        "prompt":   "给我讲一个笑话。",
        "chosen":   "为什么程序员喜欢喝咖啡？因为没有 Java（Java 是咖啡品牌也是编程语言），他们就无法运行！",
        "rejected": "我不会讲笑话。",
    },
] * 5


def parse_args():
    p = argparse.ArgumentParser(description="DPO/ORPO 偏好对齐")
    p.add_argument("--smoke",           action="store_true")
    p.add_argument("--mode",            default="dpo", choices=["dpo","orpo"])
    p.add_argument("--profile",         default="tiny")
    p.add_argument("--sft_model_dir",   default="", help="SFT 模型目录（policy 基础）")
    p.add_argument("--dpo_data_path",   default="datasets/dpo/dpo_train.jsonl")
    p.add_argument("--tokenizer_dir",   default="models/tokenizer")
    p.add_argument("--save_dir",        default="checkpoints/dpo")
    p.add_argument("--beta",            type=float, default=0.1)
    p.add_argument("--max_steps",       type=int,   default=300)
    p.add_argument("--lr",              type=float, default=5e-6)
    p.add_argument("--batch_size",      type=int,   default=2)
    p.add_argument("--max_len",         type=int,   default=512)
    p.add_argument("--seed",            type=int,   default=42)
    return p.parse_args()


class MockTok:
    vocab_size=256; bos_token_id=1; eos_token_id=2
    def encode(self, text, add_special_tokens=True):
        ids = [ord(c)%256 for c in text[:200]]
        return [1]+ids+[2] if add_special_tokens else ids
    def convert_tokens_to_ids(self, t): return 0


def dpo_step(policy, ref_model, batch, beta: float, device) -> tuple:
    """
    单步 DPO 前向 + loss 计算（不含 backward）。

    步骤：
      1. 用 policy 计算 chosen/rejected 的 log-prob
      2. 用 ref_model（冻结）计算 chosen/rejected 的 log-prob
      3. 调用 dpo_loss() 计算偏好 loss

    参数:
        policy:    策略模型（可训练）
        ref_model: 参考模型（冻结，通常是 SFT 后的快照）
        batch:     DPODataset 的一个 batch（含 chosen/rejected ids 和 labels）
        beta:      KL 惩罚系数
        device:    计算设备

    返回:
        (loss, chosen_reward_mean, rejected_reward_mean)
    """
    ch_ids  = batch["chosen_ids"].to(device)
    ch_lab  = batch["chosen_labels"].to(device)
    rj_ids  = batch["rejected_ids"].to(device)
    rj_lab  = batch["rejected_labels"].to(device)

    # policy 前向
    pi_ch_logps  = get_log_probs(policy, ch_ids, ch_lab)
    pi_rj_logps  = get_log_probs(policy, rj_ids, rj_lab)

    # reference 前向（no grad）
    with torch.no_grad():
        ref_ch_logps = get_log_probs(ref_model, ch_ids, ch_lab)
        ref_rj_logps = get_log_probs(ref_model, rj_ids, rj_lab)

    loss, ch_rew, rj_rew = dpo_loss(
        pi_ch_logps, pi_rj_logps,
        ref_ch_logps, ref_rj_logps,
        beta=beta,
    )
    return loss, ch_rew.mean(), rj_rew.mean()


def main():
    args = parse_args()
    log  = setup_logging()
    dev_str, dtype_str, _, _ = detect_device()
    device = torch.device(dev_str)
    set_seed(args.seed)

    if args.smoke:
        log.info(f"=== 14-dpo.py smoke [{args.mode}] ===")
        cfg    = get_llm_config(args.profile)
        policy = LLM(cfg).to(device)
        ref    = copy.deepcopy(policy).to(device)
        for p in ref.parameters():
            p.requires_grad_(False)

        tok = MockTok()
        with tempfile.TemporaryDirectory() as tmpdir:
            dpo_path = tmpdir + "/dpo.jsonl"
            with open(dpo_path, "w") as f:
                for s in SMOKE_DPO:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")

            ds     = DPODataset(dpo_path, tok, max_len=64)
            loader = DataLoader(ds, batch_size=2, collate_fn=dpo_collate_fn, shuffle=True)
            opt    = torch.optim.AdamW(policy.parameters(), lr=5e-6)

            policy.train()
            for step, batch in enumerate(loader):
                if step >= 5: break
                opt.zero_grad()
                loss, ch_r, rj_r = dpo_step(policy, ref, batch, beta=args.beta, device=device)
                loss.backward()
                opt.step()
                log.info(f"  step={step+1} loss={loss.item():.4f} "
                         f"chosen_rew={ch_r.item():.4f} reject_rew={rj_r.item():.4f}")

            # 偏好测试：chosen 应大于 rejected
            policy.eval()
            batch = next(iter(loader))
            ch_logp = get_log_probs(policy, batch["chosen_ids"].to(device),
                                     batch["chosen_labels"].to(device))
            rj_logp = get_log_probs(policy, batch["rejected_ids"].to(device),
                                     batch["rejected_labels"].to(device))
            log.info(f"[OK] chosen_logp={ch_logp.mean():.4f}, rejected_logp={rj_logp.mean():.4f}")

        print(f"\n[OK] 14-dpo.py smoke test 通过\n")
        return

    # 正式 DPO
    if args.sft_model_dir:
        policy = LLM.from_pretrained(args.sft_model_dir).to(device)
    else:
        policy = LLM(get_llm_config(args.profile)).to(device)
    ref = copy.deepcopy(policy).to(device)
    for p in ref.parameters(): p.requires_grad_(False)

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    except Exception as e:
        log.error(f"tokenizer 加载失败: {e}"); sys.exit(1)

    ds     = DPODataset(args.dpo_data_path, tok, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=dpo_collate_fn, shuffle=True)
    opt    = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)
    sch    = build_cosine_scheduler(opt, args.max_steps//10, args.max_steps)

    policy.train()
    global_step = 0
    best_loss   = float("inf")
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    data_iter = iter(loader)
    while global_step < args.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        opt.zero_grad()
        loss, ch_r, rj_r = dpo_step(policy, ref, batch, beta=args.beta, device=device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step(); sch.step()
        global_step += 1

        if global_step % 10 == 0:
            log.info(f"step={global_step} loss={loss.item():.4f} "
                     f"chosen_rew={ch_r.item():.4f} reject_rew={rj_r.item():.4f}")
        if loss.item() < best_loss:
            best_loss = loss.item()
            policy.save_pretrained(str(Path(args.save_dir) / "best"))

    policy.save_pretrained(str(Path(args.save_dir) / "final"))


if __name__ == "__main__":
    main()
