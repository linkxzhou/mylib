"""
llm_from0/trainer.py
通用训练循环：预训练、SFT、LoRA、DPO 等所有训练阶段复用同一 Trainer 框架。

## 设计思路
  不依赖 HuggingFace Trainer（避免过度封装，方便学习和定制），
  自行实现核心训练功能：
    - 梯度累积（Gradient Accumulation）：等效增大 batch size
    - 混合精度训练（AMP）：float16/bfloat16 加速，降低显存
    - 梯度裁剪（Gradient Clipping）：防止梯度爆炸
    - Checkpoint 保存/加载：支持断点续训
    - 验证损失评估：训练期间监控泛化情况

## 损失函数接口
  通过 loss_fn 参数注入不同阶段的 loss 计算逻辑：
    - 预训练：loss_fn = pretrain_loss_fn（next-token prediction）
    - SFT：   loss_fn = sft_loss_fn（label mask 版 cross-entropy）
    - DPO：   不使用此 Trainer（DPO 有自己的训练循环）
    - LoRA：  与 SFT 共用同一 loss_fn（只是模型参数不同）

## Cosine LR Schedule
  build_cosine_scheduler() 实现 warmup + cosine decay 学习率调度：
    1~warmup_steps:     线性从 0 升到峰值
    warmup~max_steps:   cosine 从 1.0 衰减到 min_lr_ratio
"""
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger("llm_from0")


class Trainer:
    """
    轻量级通用训练器（不依赖 HuggingFace）。

    特性：
      - 梯度累积：grad_accum > 1 时，多个 micro-batch 的梯度累加后再 step
      - AMP（自动混合精度）：仅在 CUDA + float16/bfloat16 时启用
        - float16 使用 GradScaler（防止梯度下溢）
        - bfloat16 不需要 GradScaler（数值范围更大）
        - MPS 和 CPU 不支持 AMP，自动回退 float32
      - 梯度裁剪：每步 clip_grad_norm_，防止梯度爆炸
      - 断点续训：load_checkpoint() 恢复 step/model/optimizer/scheduler 状态
      - 灵活 loss：通过 loss_fn 参数注入自定义 loss 函数

    参数:
        model:        要训练的模型（nn.Module）
        optimizer:    优化器（通常 AdamW）
        scheduler:    LR 调度器（通常 cosine with warmup）
        train_loader: 训练数据 DataLoader
        valid_loader: 验证数据 DataLoader（None = 不做验证）
        device:       计算设备字符串（"cpu" / "cuda" / "mps"）
        dtype:        训练精度（"float32" / "float16" / "bfloat16"）
        grad_accum:   梯度累积步数（等效 batch_size = batch_size × grad_accum）
        max_steps:    最大训练步数
        eval_every:   每隔多少步做一次验证
        save_every:   每隔多少步保存一次 checkpoint
        save_dir:     checkpoint 保存目录
        log_every:    每隔多少步打印一次训练日志
        max_norm:     梯度裁剪的最大范数（通常 1.0）
        loss_fn:      自定义 loss 函数（None 时使用标准 dict-based 前向）
                      签名：fn(model, batch) → loss_tensor
    """

    def __init__(
        self,
        model:        nn.Module,
        optimizer:    torch.optim.Optimizer,
        scheduler,                             # LR scheduler（任意 PyTorch scheduler）
        train_loader: DataLoader,
        valid_loader: Optional[DataLoader] = None,
        device:       str   = "cpu",
        dtype:        str   = "float32",
        grad_accum:   int   = 1,
        max_steps:    int   = 1000,
        eval_every:   int   = 100,
        save_every:   int   = 500,
        save_dir:     str   = "checkpoints",
        log_every:    int   = 10,
        max_norm:     float = 1.0,
        loss_fn:      Optional[Callable] = None,
    ):
        self.model        = model
        self.optimizer    = optimizer
        self.scheduler    = scheduler
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.device       = device
        self.grad_accum   = grad_accum
        self.max_steps    = max_steps
        self.eval_every   = eval_every
        self.save_every   = save_every
        self.save_dir     = Path(save_dir)
        self.log_every    = log_every
        self.max_norm     = max_norm
        self.loss_fn      = loss_fn

        # ── AMP（自动混合精度）配置 ──────────────
        _dtypes = {
            "float32":  torch.float32,
            "float16":  torch.float16,
            "bfloat16": torch.bfloat16,
        }
        self.torch_dtype = _dtypes.get(dtype, torch.float32)

        # AMP 仅在 CUDA 设备上有效（MPS 和 CPU 不支持 torch.autocast）
        self.use_amp = dtype in ("float16", "bfloat16") and device.startswith("cuda")

        # float16 需要 GradScaler 防止梯度下溢
        # bfloat16 的数值范围与 float32 相近，不需要 GradScaler
        self.scaler = (torch.cuda.amp.GradScaler()
                       if (self.use_amp and dtype == "float16")
                       else None)

        # 确保保存目录存在
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 训练状态
        self.global_step  = 0              # 当前训练步数（断点续训时从 checkpoint 恢复）
        self.best_val_loss = float("inf")  # 最优验证损失（用于保存 best.pt）

    def _forward_loss(self, batch) -> torch.Tensor:
        """
        统一的 loss 计算接口。

        若提供了 loss_fn，使用自定义计算；
        否则使用标准的 dict-based 模型前向（适合 model(**batch) 风格）。

        参数:
            batch: DataLoader 返回的 batch（dict 或 tuple）

        返回:
            torch.Tensor: scalar loss
        """
        if self.loss_fn is not None:
            # 自定义 loss 函数（预训练、SFT 各自注入）
            return self.loss_fn(self.model, batch)

        # 标准前向：batch 是 dict，模型接受 **batch 参数
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        out = self.model(**batch)
        if isinstance(out, dict):
            return out["loss"]
        return out[0]  # 兼容返回 tuple 的模型

    def _eval_loss(self) -> float:
        """
        在验证集上计算平均 loss（不更新梯度）。

        返回:
            float: 平均验证损失，无验证集时返回 0.0
        """
        if self.valid_loader is None:
            return 0.0
        self.model.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for batch in self.valid_loader:
                # 验证时也可使用 AMP（加速计算）
                dev = self.device.split(":")[0]  # "cuda:0" → "cuda"
                with torch.autocast(device_type=dev, dtype=self.torch_dtype,
                                    enabled=self.use_amp):
                    loss = self._forward_loss(batch)
                total += loss.item()
                n += 1
        self.model.train()
        return total / max(n, 1)  # 防止除零

    def _save_checkpoint(self, name: str):
        """
        保存完整训练状态（可用于断点续训）。

        保存内容：
          - global_step：当前步数
          - model state_dict：模型权重
          - optimizer state_dict：优化器状态（动量等）
          - scheduler state_dict：LR 调度器状态（可选）

        参数:
            name: checkpoint 文件名（如 "best.pt"，"step_1000.pt"，"final.pt"）
        """
        path = self.save_dir / name
        state = {
            "step":      self.global_step,
            "model":     self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            state["scheduler"] = self.scheduler.state_dict()
        torch.save(state, path)
        logger.info(f"checkpoint 保存: {path}（step={self.global_step}）")

    def load_checkpoint(self, path: str):
        """
        加载 checkpoint，恢复训练状态（断点续训）。

        注意：需要在构建 model/optimizer/scheduler 后调用，
        因为 load_state_dict 需要已存在的对象。

        参数:
            path: checkpoint 文件路径
        """
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state and self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.global_step = state.get("step", 0)
        logger.info(f"checkpoint 加载: {path}，恢复到 step={self.global_step}")

    def train(self):
        """
        主训练循环。

        循环结构：
          while global_step < max_steps:
              zero_grad()
              for micro_step in range(grad_accum):
                  batch → forward → loss / grad_accum → backward
              clip_grad_norm → optimizer.step → scheduler.step
              global_step += 1
              if eval:   compute val_loss, save best.pt
              if save:   save step_N.pt
          save final.pt

        梯度累积细节：
          - 每个 micro_step 的 loss 都除以 grad_accum（保证梯度尺度不变）
          - 累积 grad_accum 步后统一 optimizer.step（等效于大 batch）
          - AMP + GradScaler 时，scale 和 unscale 操作都在累积后进行
        """
        self.model.to(self.device)
        self.model.train()
        data_iter = iter(self.train_loader)

        t0 = time.time()
        loss_accum = 0.0  # 累积 loss 用于日志显示（非梯度累积）

        logger.info(
            f"开始训练: max_steps={self.max_steps}, "
            f"grad_accum={self.grad_accum}, "
            f"device={self.device}, "
            f"use_amp={self.use_amp}"
        )

        while self.global_step < self.max_steps:
            # ── 梯度累积循环 ──────────────────────
            self.optimizer.zero_grad(set_to_none=True)  # set_to_none 更高效
            for micro_step in range(self.grad_accum):
                # 数据迭代（自动循环）
                try:
                    batch = next(data_iter)
                except StopIteration:
                    # 数据集遍历完，重新开始（预训练常用多 epoch）
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)

                # AMP autocast 上下文（CUDA 时使用 fp16/bf16，否则无效）
                dev = self.device.split(":")[0]  # 提取设备类型（"cuda"/"mps"/"cpu"）
                with torch.autocast(device_type=dev, dtype=self.torch_dtype,
                                    enabled=self.use_amp):
                    loss = self._forward_loss(batch)
                    # 梯度累积时除以步数，保证梯度尺度与单步等价
                    loss = loss / self.grad_accum

                # 反向传播
                if self.scaler:
                    # float16 + GradScaler：缩放 loss 防止梯度下溢
                    self.scaler.scale(loss).backward()
                else:
                    # float32 或 bfloat16：直接反向传播
                    loss.backward()

                loss_accum += loss.item()  # 记录用于日志（未乘 grad_accum）

            # ── 梯度裁剪 + 参数更新 ──────────────
            if self.scaler:
                # GradScaler 需要先 unscale 才能 clip
                self.scaler.unscale_(self.optimizer)

            # 梯度裁剪（防止梯度爆炸，max_norm=1.0 是标准值）
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)

            if self.scaler:
                # GradScaler step：若梯度包含 inf/nan 则跳过本步
                self.scaler.step(self.optimizer)
                self.scaler.update()  # 更新缩放因子
            else:
                self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()  # 更新学习率

            self.global_step += 1

            # ── 训练日志 ─────────────────────────
            if self.global_step % self.log_every == 0:
                dt  = time.time() - t0
                lr  = self.optimizer.param_groups[0]["lr"]  # 当前学习率
                # loss_accum 是 log_every 步内的平均 loss
                avg_loss = loss_accum / self.log_every * self.grad_accum
                logger.info(
                    f"step={self.global_step}/{self.max_steps} "
                    f"loss={avg_loss:.4f} "
                    f"lr={lr:.2e} "
                    f"time={dt:.1f}s"
                )
                loss_accum = 0.0  # 重置累积
                t0 = time.time()

            # ── 验证评估 ─────────────────────────
            if self.global_step % self.eval_every == 0:
                val_loss = self._eval_loss()
                logger.info(f"  [验证] step={self.global_step} "
                            f"val_loss={val_loss:.4f}")
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best.pt")  # 保存最优模型

            # ── 定期 checkpoint ──────────────────
            if self.global_step % self.save_every == 0:
                self._save_checkpoint(f"step_{self.global_step}.pt")

        # ── 训练结束 ─────────────────────────────
        self._save_checkpoint("final.pt")
        logger.info(f"训练完成 ✓  total_steps={self.global_step}, "
                    f"best_val_loss={self.best_val_loss:.4f}")


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    构建带 warmup 的 Cosine 学习率调度器。

    ## 调度策略
      phase 1（warmup）：step 1~warmup_steps
          lr = base_lr × (step / warmup_steps)
          从 0 线性升到峰值（防止初期梯度过大不稳定）

      phase 2（cosine decay）：step warmup_steps~max_steps
          progress = (step - warmup) / (max - warmup)  ∈ [0, 1]
          lr = base_lr × max(0.5 × (1 + cos(π × progress)), min_lr_ratio)
          从 1.0 平滑衰减到 min_lr_ratio

    ## 为什么用 Cosine？
      - 比线性衰减更平滑，训练末期学习率慢慢归零，有利于收敛
      - 相比 StepLR，不会有突然的 lr 下降导致 loss 跳变
      - 实践中是语言模型训练的标准选择

    参数:
        optimizer:     要调度的优化器
        warmup_steps:  warmup 步数（通常 max_steps 的 1%~5%）
        max_steps:     总训练步数
        min_lr_ratio:  学习率最小倍率（0.1 = 最低降到峰值的 10%）

    返回:
        LambdaLR 调度器（每步调用一次 scheduler.step()）

    示例:
        optimizer = AdamW(model.parameters(), lr=3e-4)
        scheduler = build_cosine_scheduler(optimizer, warmup_steps=100, max_steps=10000)
        # 训练步：
        loss.backward()
        optimizer.step()
        scheduler.step()
    """
    def lr_lambda(step: int) -> float:
        """
        返回当前步的学习率倍率（乘以 base_lr 得到实际 lr）。
        """
        if step < warmup_steps:
            # warmup 阶段：线性升温
            return step / max(warmup_steps, 1)

        # cosine 衰减阶段
        progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
        # cosine 从 1.0 衰减到 0（half period）
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        # 加下界 min_lr_ratio，防止 lr 降到零
        return max(cosine, min_lr_ratio)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
