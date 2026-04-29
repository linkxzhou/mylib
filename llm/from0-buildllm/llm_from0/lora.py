"""
llm_from0/lora.py
LoRA（Low-Rank Adaptation）实现：在现有 Linear 层上注入低秩适配矩阵。

## 什么是 LoRA？
  参考论文：LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)

  核心思想：预训练模型的权重更新量 ΔW 具有"内在低秩"特性。
  LoRA 不直接更新 W，而是用两个小矩阵 A（r×d_in）和 B（d_out×r）近似：
    ΔW = B @ A
  推理时：output = x @ W^T + x @ A^T @ B^T × (α/r)

  好处：
    - 只需训练 A 和 B，参数量仅为 r×(d_in + d_out)，远少于 W 的 d_in×d_out
    - 原始权重 W 完全冻结，不会遗忘预训练知识
    - 收敛后可将 LoRA 合并回 W，推理无额外开销

## 典型参数
  - r（秩）：4~64，越大表达力越强但参数越多，推荐 8~16
  - alpha：scaling 因子，通常设为 2×r 或与 r 相等
  - scaling = alpha / r：控制 LoRA 权重相对于原始权重的"影响力"

## 使用方式
  1. inject_lora(model) → 在目标层注入 LoRALinear
  2. freeze_base_model(model) → 冻结非 LoRA 参数
  3. 正常训练（只有 lora_A/lora_B 有梯度）
  4. save_lora_adapter → 只保存 lora_A/lora_B（极小文件）
  5. 推理前 merge_lora_weights → 无额外开销

## Apple MPS 注意事项
  注入后必须将 LoRALinear 中的新参数迁移到 MPS 设备，
  原 Linear.weight 已在设备上，但新建的 lora_A/lora_B 默认在 CPU。
  inject_lora() 已自动处理此问题（_dev 参数）。
"""
import logging
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger("llm_from0")


class LoRALinear(nn.Module):
    """
    LoRA 版本的 Linear 层，将原始 nn.Linear 的权重冻结，
    并添加低秩适配矩阵 A 和 B。

    前向计算：
        output = x @ W^T + (lora_B(lora_A(dropout(x)))) × scaling
        其中 scaling = alpha / r

    初始化策略：
        - lora_A：kaiming_uniform（与 PyTorch 默认 Linear 初始化一致）
        - lora_B：全零初始化（保证初始时 LoRA 增量为 0，不破坏原模型行为）

    参数:
        linear: 要适配的原始 nn.Linear 层
        r:      LoRA 秩（低秩维度），推荐 8~16
        alpha:  scaling 因子，scaling = alpha / r
        dropout: lora_A 前的 Dropout，防止过拟合（推荐 0.05）
    """

    def __init__(
        self,
        linear:  nn.Linear,
        r:       int   = 8,
        alpha:   int   = 16,
        dropout: float = 0.05,
    ):
        super().__init__()
        # 保留原始权重引用（共享内存，不复制）
        self.weight = linear.weight    # [out_features, in_features]，冻结
        self.bias   = linear.bias      # [out_features] 或 None，冻结

        in_f  = linear.in_features
        out_f = linear.out_features
        self.r       = r
        # scaling 控制 LoRA 增量的幅度相对于原始权重的比例
        self.scaling = alpha / r

        # ── LoRA 低秩矩阵 ────────────────────────
        # lora_A: 降维矩阵 [in_features → r]
        self.lora_A = nn.Linear(in_f, r,     bias=False)
        # lora_B: 升维矩阵 [r → out_features]，初始为零（保证初始 ΔW = 0）
        self.lora_B = nn.Linear(r,    out_f, bias=False)
        # 输入 Dropout（加在 lora_A 之前，轻微正则化）
        self.drop   = nn.Dropout(dropout)

        # ── 初始化 ───────────────────────────────
        # lora_A 用 kaiming_uniform（标准 Linear 初始化）
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        # lora_B 全零初始化（确保训练开始时 LoRA 增量 ΔW = B@A = 0）
        nn.init.zeros_(self.lora_B.weight)

        # ── 冻结原始权重 ─────────────────────────
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        LoRA 前向：base output + LoRA 增量

        base:   x @ W^T + bias（原始 Linear 的输出）
        delta:  lora_B(lora_A(dropout(x))) × scaling
        output: base + delta
        """
        # 使用 F.linear 直接调用原始权重（不通过 nn.Linear forward，避免双重 bias）
        base = nn.functional.linear(x, self.weight, self.bias)
        # LoRA 增量：dropout → lora_A（降维）→ lora_B（升维）→ 缩放
        lora = self.lora_B(self.lora_A(self.drop(x))) * self.scaling
        return base + lora

    def merge(self) -> nn.Linear:
        """
        将 LoRA 增量合并进原始权重，返回普通 nn.Linear。

        合并公式：W_merged = W + B @ A × scaling
        （注意：lora_B.weight shape = [out, r]，lora_A.weight shape = [r, in]）

        合并后：
          - 推理时使用 W_merged 做标准 Linear，无 LoRA 额外开销
          - 不可逆（原始 W 被修改）

        返回:
            nn.Linear: 含合并权重的新 Linear 层
        """
        # W_merged = W + (B_weight @ A_weight) × scaling
        # 注意：Linear.weight 的 shape 是 [out, in]，矩阵乘法方向对应
        W_merged = (self.weight
                    + (self.lora_B.weight @ self.lora_A.weight) * self.scaling)
        merged = nn.Linear(
            self.lora_A.in_features,
            self.lora_B.out_features,
            bias=(self.bias is not None),
        )
        merged.weight.data = W_merged
        if self.bias is not None:
            merged.bias.data = self.bias.data.clone()
        return merged


def inject_lora(
    model:           nn.Module,
    r:               int   = 8,
    alpha:           int   = 16,
    dropout:         float = 0.05,
    target_modules:  Optional[List[str]] = None,
    device:          Optional[str] = None,
) -> nn.Module:
    """
    向模型中所有匹配 target_modules 的 Linear 层注入 LoRA。

    工作流程：
      1. 遍历模型所有 nn.Linear 层
      2. 检查层名是否匹配 target_modules 中的任一关键词
      3. 将匹配的层替换为 LoRALinear
      4. 自动将新建的 lora_A/lora_B 迁移到与原层相同的设备

    参数:
        model:           要注入 LoRA 的模型（会原地修改）
        r:               LoRA 秩
        alpha:           scaling 因子
        dropout:         lora_A 前的 Dropout
        target_modules:  要注入的层名关键词列表（None = 使用默认列表）
                         默认: ["q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"]
        device:          强制指定设备（None = 自动检测原层设备）

    返回:
        nn.Module: 注入 LoRA 后的模型（原地修改，同一对象）

    示例:
        model = inject_lora(model, r=8, alpha=16, target_modules=["q_proj", "v_proj"])
        freeze_base_model(model)  # 冻结非 LoRA 参数
    """
    if target_modules is None:
        # 默认注入注意力的所有投影层 + FFN 的 gate/up/down
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"]

    replaced = 0
    # named_modules() 返回所有子模块（含递归），使用 list() 避免迭代时修改问题
    for name, module in list(model.named_modules()):
        # 只处理 nn.Linear 层
        if not isinstance(module, nn.Linear):
            continue
        # 检查模块名是否包含任一目标关键词
        matched = any(t in name for t in target_modules)
        if not matched:
            continue

        # ── 找到父模块并替换 ─────────────────────
        parts  = name.split(".")   # "layers.0.attn.q_proj" → ["layers", "0", "attn", "q_proj"]
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]  # "q_proj"

        # 检测原 Linear 所在的设备（MPS/CUDA/CPU）
        _dev = next(iter(module.parameters()), None)
        _dev = _dev.device if _dev is not None else None

        # 创建 LoRALinear 并迁移到同一设备
        lora_layer = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
        if _dev is not None:
            # 必须显式迁移！新建的 lora_A/lora_B 默认在 CPU
            lora_layer = lora_layer.to(_dev)

        # 替换原层
        setattr(parent, attr, lora_layer)
        replaced += 1

    logger.info(f"LoRA 注入: {replaced} 个 Linear → LoRALinear "
                f"（r={r}, alpha={alpha}）")
    return model


def freeze_base_model(model: nn.Module):
    """
    冻结模型中除 LoRA 参数外的所有参数。

    调用此函数后：
      - lora_A / lora_B 的参数：requires_grad = True（可训练）
      - 其他所有参数：requires_grad = False（冻结）

    通常在 inject_lora() 之后立即调用。

    参数:
        model: 注入了 LoRA 的模型
    """
    frozen = trainable = 0
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad_(True)
            trainable += param.numel()
        else:
            param.requires_grad_(False)
            frozen += param.numel()
    logger.info(f"冻结基础模型: 可训练={trainable/1e6:.2f}M, 冻结={frozen/1e6:.2f}M "
                f"（可训练比例: {trainable/(trainable+frozen)*100:.2f}%）")


def count_lora_params(model: nn.Module) -> Dict:
    """
    统计模型中 LoRA 参数量。

    返回:
        dict: {"total_M": float, "trainable_M": float, "ratio": float}
              ratio 是可训练参数占总参数的比例
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_M":     round(total     / 1e6, 3),
        "trainable_M": round(trainable / 1e6, 3),
        "ratio":       round(trainable / max(total, 1), 4),  # 可训练参数比例
    }


def merge_lora_weights(model: nn.Module) -> nn.Module:
    """
    将模型中所有 LoRALinear 的增量权重合并进原始权重，
    还原为普通 nn.Linear。

    合并后模型结构与注入前相同，但权重已包含 LoRA 适配的更新。
    推理无额外 LoRA 开销。

    参数:
        model: 含 LoRALinear 的模型（原地修改）

    返回:
        nn.Module: 合并后的模型
    """
    merged_count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        # 找父模块并替换为合并后的普通 Linear
        parts  = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], module.merge())
        merged_count += 1
    logger.info(f"LoRA 权重合并完成: {merged_count} 个 LoRALinear → nn.Linear")
    return model


def save_lora_adapter(model: nn.Module, path: str):
    """
    只保存 LoRA 适配器参数（lora_A 和 lora_B），忽略原始模型权重。

    优势：
      - 文件极小（通常几 MB，远小于完整模型的几 GB）
      - 可发布/分享不同任务的 LoRA adapter
      - 加载时只需合并到原始模型即可

    参数:
        model: 含 LoRA 的模型
        path:  保存路径（建议扩展名 .pt）
    """
    # 只提取 lora_A/lora_B 相关的 state_dict 条目
    state = {k: v for k, v in model.state_dict().items()
             if "lora_A" in k or "lora_B" in k}
    torch.save(state, path)
    logger.info(f"LoRA adapter 保存: {path} "
                f"（{len(state)} 个 tensor，"
                f"总大小约 {sum(v.numel()*v.element_size() for v in state.values())/1024/1024:.1f}MB）")


def load_lora_adapter(
    model:        nn.Module,
    path:         str,
    map_location: str = "cpu",
) -> nn.Module:
    """
    将 LoRA adapter 权重加载到已注入 LoRA 的模型中。

    参数:
        model:        已通过 inject_lora() 注入了 LoRALinear 的模型
        path:         adapter 文件路径
        map_location: 加载目标设备

    返回:
        nn.Module: 加载了 LoRA 权重的模型

    注意：strict=False 允许加载时存在缺失键（原始权重不在 adapter 中，这是预期行为）
    """
    state = torch.load(path, map_location=map_location, weights_only=True)
    # strict=False：只更新 state_dict 中存在的键，忽略缺失键（原始权重）
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        logger.warning(f"LoRA adapter 包含意外键: {unexpected[:5]}...")
    logger.info(f"LoRA adapter 加载: {path}, "
                f"missing={len(missing)}（预期是非 LoRA 参数）")
    return model
