"""
llm_from0/dpo.py
DPO（Direct Preference Optimization）和 ORPO 训练逻辑。

## 什么是 DPO？
  参考论文：Direct Preference Optimization: Your Language Model is Secretly a Reward Model
  (Rafailov et al., NeurIPS 2023)

  RLHF（PPO）的问题：
    - 需要单独训练奖励模型（额外数据和计算）
    - PPO 训练不稳定，超参数难调
    - 整个流程复杂，代码量大

  DPO 的核心思想：
    直接从人类偏好数据（chosen/rejected 对）优化语言模型，
    绕过显式奖励模型，等效地优化与 PPO 相同的目标。

  DPO Loss 公式：
    L_DPO(π_θ; π_ref) = -E[log σ(β × (log π_θ(y_w|x)/π_ref(y_w|x)
                                      - log π_θ(y_l|x)/π_ref(y_l|x)))]
    其中：
      y_w = chosen（偏好回答）
      y_l = rejected（不偏好回答）
      π_θ = 当前策略模型（正在训练的模型）
      π_ref = 参考模型（通常是 SFT 后的冻结模型）
      β = 偏离参考模型的惩罚系数（通常 0.1）

## 什么是 ORPO？
  参考论文：ORPO: Monolithic Preference Optimization without Reference Model
  (Hong et al., 2024)

  ORPO 将 SFT loss 和偏好对齐合并为一个目标，
  不需要参考模型（更轻量），适合资源受限的场景：
    L_ORPO = L_SFT + λ × L_OR
    L_OR = -log σ(log_odds_ratio(chosen) - log_odds_ratio(rejected))

## 数据格式
  每条样本：{"prompt": [...messages], "chosen": [...messages], "rejected": [...messages]}
  或简单字符串：{"prompt": str, "chosen": str, "rejected": str}
"""
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("llm_from0")


# ─────────────────────────────────────────────
# DPO Loss
# ─────────────────────────────────────────────

def dpo_loss(
    policy_chosen_logps:   torch.Tensor,  # [B] 策略模型对 chosen 的平均 log-prob
    policy_rejected_logps: torch.Tensor,  # [B] 策略模型对 rejected 的平均 log-prob
    ref_chosen_logps:      torch.Tensor,  # [B] 参考模型对 chosen 的平均 log-prob
    ref_rejected_logps:    torch.Tensor,  # [B] 参考模型对 rejected 的平均 log-prob
    beta:            float = 0.1,         # 偏离参考模型的惩罚系数
    label_smoothing: float = 0.0,         # 标签平滑（防止过度自信）
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    计算 DPO loss（Rafailov et al., 2023）。

    核心直觉：
      - 如果策略模型在 chosen 上比参考模型改进更多（相对于 rejected），则 loss 降低
      - β 越大，对偏离参考模型的惩罚越重（保持更接近 SFT 基座）
      - β 越小，偏好对齐效果越强，但可能产生 reward hacking

    参数:
        policy_chosen_logps:   策略模型 log P(y_w | x)，[B] 标量
        policy_rejected_logps: 策略模型 log P(y_l | x)，[B] 标量
        ref_chosen_logps:      参考模型 log P(y_w | x)，[B] 标量（不需要梯度）
        ref_rejected_logps:    参考模型 log P(y_l | x)，[B] 标量（不需要梯度）
        beta:                  KL 惩罚系数（默认 0.1，实践中 0.05~0.5）
        label_smoothing:       标签平滑系数（0=标准 DPO，推荐 0~0.1）

    返回:
        (loss, chosen_rewards, rejected_rewards)
        - loss:             DPO loss scalar（用于反向传播）
        - chosen_rewards:   [B] chosen 的隐式奖励（已 detach，仅用于监控）
        - rejected_rewards: [B] rejected 的隐式奖励（已 detach，仅用于监控）
    """
    # ── 计算相对 log-ratio ────────────────────
    # π_log_ratio[b] = log π_θ(y_w_b|x) - log π_θ(y_l_b|x)
    pi_log_ratio  = policy_chosen_logps  - policy_rejected_logps
    # ref_log_ratio[b] = log π_ref(y_w_b|x) - log π_ref(y_l_b|x)
    ref_log_ratio = ref_chosen_logps     - ref_rejected_logps

    # DPO logits: β × (Δ_policy - Δ_reference)
    # 越大说明策略模型比参考模型更"偏好" chosen
    logits = beta * (pi_log_ratio - ref_log_ratio)

    # ── Loss 计算 ─────────────────────────────
    if label_smoothing > 0:
        # 标签平滑：混合正负样本 loss，防止策略模型过于极端
        loss = (
            -F.logsigmoid(logits)  * (1 - label_smoothing)   # 正样本 loss
            - F.logsigmoid(-logits) * label_smoothing          # 负样本平滑
        ).mean()
    else:
        # 标准 DPO loss：-log σ(logits)
        # 等效于 binary cross-entropy：chosen vs rejected
        loss = -F.logsigmoid(logits).mean()

    # ── 隐式奖励（仅用于监控，不参与梯度）─────
    # DPO 的隐式奖励 r(x, y) = β × log(π_θ(y|x) / π_ref(y|x))
    chosen_rewards   = beta * (policy_chosen_logps   - ref_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()

    return loss, chosen_rewards, rejected_rewards


def orpo_loss(
    policy_chosen_logps:   torch.Tensor,  # [B] 策略模型对 chosen 的 log-prob
    policy_rejected_logps: torch.Tensor,  # [B] 策略模型对 rejected 的 log-prob
    chosen_loss:           torch.Tensor,  # SFT cross-entropy loss on chosen（scalar）
    lambda_: float = 0.1,                 # ORPO 的偏好损失权重
) -> torch.Tensor:
    """
    ORPO Loss（Hong et al., 2024）：合并 SFT 和偏好对齐，无需参考模型。

    ORPO 公式：
        L_ORPO = L_SFT + λ × L_OR
        L_OR = -log σ(log_odds_ratio(w) - log_odds_ratio(l))

    log_odds_ratio(y|x) = log P(y|x) / (1 - P(y|x))
                        ≈ log_prob - log(1 - exp(log_prob))

    直觉：
      - L_SFT 确保模型仍能生成 chosen 的回答（保持语言能力）
      - L_OR 鼓励 chosen 的胜算比（odds ratio）高于 rejected（偏好对齐）
      - λ 控制两个目标的权重（推荐 0.1）

    优势：只需一个模型（策略模型），不需要冻结的参考模型

    参数:
        policy_chosen_logps:   策略模型 log P(y_w | x)，[B]
        policy_rejected_logps: 策略模型 log P(y_l | x)，[B]
        chosen_loss:           SFT loss（对 chosen 回答的交叉熵）
        lambda_:               偏好 loss 权重

    返回:
        torch.Tensor: ORPO 总 loss scalar
    """
    def _log_odds(logps: torch.Tensor) -> torch.Tensor:
        """
        计算 log odds ratio：log(p / (1-p)) = logp - log(1 - exp(logp))
        clamp 防止 exp(logp) 溢出到 1（数值稳定性）
        """
        return (logps
                - torch.log(1 - torch.exp(logps).clamp(max=1 - 1e-6)))

    # log odds ratio 差值（chosen 相对 rejected 的胜算比的对数）
    log_odds = _log_odds(policy_chosen_logps) - _log_odds(policy_rejected_logps)

    # ORPO 偏好 loss：-log σ(log_odds)，希望 chosen 的 odds 更高
    orpo = -F.logsigmoid(log_odds).mean()

    # 合并 SFT loss + λ × ORPO loss
    return chosen_loss + lambda_ * orpo


# ─────────────────────────────────────────────
# Log-probabilities 计算工具
# ─────────────────────────────────────────────

def get_log_probs(
    model:     nn.Module,
    input_ids: torch.Tensor,   # [B, T] token ids
    labels:    torch.Tensor,   # [B, T] -100=忽略，其他=真实 token
) -> torch.Tensor:
    """
    计算模型对每个样本的平均 log-probability（只统计 label != -100 的位置）。

    用于 DPO 的 log-prob 计算，同时支持策略模型（需梯度）和参考模型（不需梯度）。

    原理：
      - LLM 前向：logits = model(input_ids)  [B, T, V]
      - shift：logits[t] 用于预测 labels[t+1]
      - log_prob[b] = mean(log_softmax(logits)[b, t, labels[b, t+1]])  对 t in valid_positions

    参数:
        model:     LLM 模型（调用前应已设置 requires_grad 和 eval/train 模式）
        input_ids: [B, T] 输入 token ids
        labels:    [B, T] 标签，-100 位置不计入 log-prob

    返回:
        torch.Tensor: [B] 每个样本的平均 log-prob（负值，越接近 0 说明模型越自信）
    """
    # 根据模型的 training 状态决定是否计算梯度
    # 策略模型（training=True）：需要梯度
    # 参考模型（training=False 或 torch.no_grad()）：不需要梯度
    ctx = torch.no_grad() if not model.training else torch.enable_grad()
    with ctx:
        out    = model(input_ids=input_ids)
        logits = out["logits"] if isinstance(out, dict) else out.logits

    # ── 对齐：shift 一位 ───────────────────────
    # logits[:, :-1] 预测 labels[:, 1:]（即 next-token prediction）
    logits  = logits[:, :-1, :].contiguous()   # [B, T-1, V]
    targets = labels[:, 1:].contiguous()        # [B, T-1]

    # ── 计算 log-softmax 并 gather 目标位置 ──
    logps    = F.log_softmax(logits, dim=-1)    # [B, T-1, V]
    # mask：忽略 -100 位置（padding 或非 assistant 部分）
    mask     = targets != -100                  # [B, T-1] bool

    # 将 -100 替换为 0（gather 需要有效 index，但这些位置会被 mask 掉）
    targets_cl = targets.clone().clamp(min=0)   # [B, T-1]
    # gather 取每个位置目标 token 的 log-prob
    gathered   = logps.gather(-1, targets_cl.unsqueeze(-1)).squeeze(-1)  # [B, T-1]

    # 屏蔽 mask 为 False 的位置（乘 0）
    gathered   = gathered * mask.float()         # 非有效位置置 0

    # 每个样本的平均 log-prob（归一化有效位置数）
    seq_logps  = gathered.sum(-1) / mask.float().sum(-1).clamp(min=1)  # [B]
    return seq_logps


# ─────────────────────────────────────────────
# DPO Dataset
# ─────────────────────────────────────────────

from torch.utils.data import Dataset
from .sft_data import messages_to_text, build_labels_with_mask


class DPODataset(Dataset):
    """
    DPO 训练数据集，每条样本包含：
      - prompt（问题/上下文）
      - chosen（人类偏好的回答）
      - rejected（人类不偏好的回答）

    支持的输入格式：
      1. messages 格式：
         {"prompt": [messages], "chosen": [messages], "rejected": [messages]}
         其中 messages = [{"role": "user", "content": "..."}, ...]
      2. 字符串格式（简化）：
         {"prompt": "问题", "chosen": "偏好回答", "rejected": "拒绝回答"}

    输出每条样本包含：
      - chosen_ids/chosen_labels:    chosen 完整序列（含 prompt）
      - rejected_ids/rejected_labels: rejected 完整序列（含 prompt）

    参数:
        jsonl_path: DPO 数据文件路径（每行一个 JSON 对象）
        tokenizer:  tokenizer 实例
        max_len:    最大序列长度（超长截断）
    """

    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 1024):
        self.samples   = []
        self.tokenizer = tokenizer
        self.max_len   = max_len

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        logger.info(f"DPODataset: {len(self.samples):,} 样本 ← {jsonl_path}")

    def _encode_one(
        self,
        prompt_msgs:   list,  # prompt 消息列表
        response_msgs: list,  # 回答消息列表（chosen 或 rejected）
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将 prompt + response 拼接为完整序列，并构建 label mask。

        返回:
            (ids_tensor, labels_tensor): 均为 [T] long tensor
        """
        msgs = prompt_msgs + response_msgs    # 完整对话：prompt + 回答
        text = messages_to_text(msgs)
        ids  = self.tokenizer.encode(text, add_special_tokens=True)[:self.max_len]
        # 构建标签：只有 assistant 回答部分（response_msgs）参与 loss
        labels = build_labels_with_mask(ids, self.tokenizer, msgs)
        return (torch.tensor(ids,    dtype=torch.long),
                torch.tensor(labels, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回 chosen 和 rejected 的编码序列。
        """
        s = self.samples[idx]

        # 兼容字符串格式和 messages 格式
        if isinstance(s.get("prompt"), str):
            # 简单字符串格式
            prompt_msgs = [{"role": "user",      "content": s["prompt"]}]
            ch_msgs     = [{"role": "assistant",  "content": s["chosen"]}]
            rj_msgs     = [{"role": "assistant",  "content": s["rejected"]}]
        else:
            # messages 格式
            prompt_msgs = s.get("prompt",   [])
            ch_msgs     = s.get("chosen",   [])
            rj_msgs     = s.get("rejected", [])

        # 编码 chosen 和 rejected 序列
        ch_ids, ch_labels = self._encode_one(prompt_msgs, ch_msgs)
        rj_ids, rj_labels = self._encode_one(prompt_msgs, rj_msgs)

        return {
            "chosen_ids":      ch_ids,
            "chosen_labels":   ch_labels,
            "rejected_ids":    rj_ids,
            "rejected_labels": rj_labels,
        }


def dpo_collate_fn(batch: list, pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """
    DPO DataLoader 的 collate 函数：将 chosen/rejected 对分别 pad 到相同长度。

    参数:
        batch:  __getitem__ 返回的样本列表
        pad_id: input_ids 的 padding token id

    返回:
        dict: 包含四个键的 padded tensor dict
          - chosen_ids:      [B, T_ch_max]
          - chosen_labels:   [B, T_ch_max]
          - rejected_ids:    [B, T_rj_max]
          - rejected_labels: [B, T_rj_max]
        注意：chosen 和 rejected 的最大长度可能不同
    """
    def _pad(key: str, pad_val: int) -> torch.Tensor:
        """将 batch 中指定 key 的所有序列 pad 到同一长度"""
        seqs = [b[key] for b in batch]
        ml   = max(s.size(0) for s in seqs)
        out  = torch.full((len(seqs), ml), pad_val, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, :s.size(0)] = s  # 左对齐填入
        return out

    return {
        "chosen_ids":      _pad("chosen_ids",      pad_id),   # input 用 0 pad
        "chosen_labels":   _pad("chosen_labels",   -100),     # label 用 -100 pad
        "rejected_ids":    _pad("rejected_ids",    pad_id),
        "rejected_labels": _pad("rejected_labels", -100),
    }
