"""
llm_from0/moe.py
Mixture of Experts（混合专家）FFN，可替换普通 SwiGLU FFN。

## 什么是 MoE？
  MoE 将 FFN 层替换为多个"专家"网络（Expert）+ 一个路由器（Router）。
  每次前向传播时，路由器为每个 token 选择 Top-k 个专家处理，
  其他专家不参与计算（稀疏激活），理论上以较少的计算量实现更大的参数规模。

  优点：
    - 相同计算量下，模型容量更大（参数量更多）
    - 不同 token 可以使用不同专家，增加模型多样性
  缺点：
    - 负载不均衡问题（部分专家被过度使用）
    - 需要额外的负载均衡 loss 约束路由器
    - 实现和调试更复杂

## 本实现
  - 每个专家：SwiGLU FFN（独立的 gate/up/down 矩阵）
  - 路由器：单层 Linear + TopK + Softmax
  - 负载均衡：Switch Transformer 风格的 auxiliary loss

## 参考论文
  - Switch Transformer (Fedus et al., 2021): 最早系统化 MoE 训练方法
  - Mixtral (Mistral AI, 2023): 8x7B MoE，实际效果与 Llama2-70B 相当

## 注意
  本模块默认关闭（config.use_moe=False），不影响主线训练流程。
  启用时会增加训练不稳定性，建议先熟悉基础 LLM 训练后再开启。
"""
import logging
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("llm_from0")


# ─────────────────────────────────────────────
# 单个专家：SwiGLU FFN
# ─────────────────────────────────────────────

class ExpertFFN(nn.Module):
    """
    单个专家的 SwiGLU 前馈网络。

    与 transformer.py 中的 SwiGLUFFN 结构相同，
    每个专家拥有独立的 gate/up/down 权重矩阵。

    计算：
        output = down(silu(gate(x)) * up(x))

    其中 silu(x) = x * sigmoid(x)，即 Swish 激活函数。
    """

    def __init__(self, hidden_size: int, intermediate_size: int):
        """
        参数:
            hidden_size:       输入/输出维度 H
            intermediate_size: FFN 中间维度 I（通常 4H 或 8/3 H）
        """
        super().__init__()
        # gate projection: H → I（决定"开关"程度）
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        # up projection: H → I（与 gate 逐元素相乘）
        self.up   = nn.Linear(hidden_size, intermediate_size, bias=False)
        # down projection: I → H（降维输出）
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        SwiGLU 前向：output = down(silu(gate(x)) * up(x))
        """
        # silu(gate(x)) 作为"门控"信号，与 up(x) 逐元素相乘后下投影
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ─────────────────────────────────────────────
# 路由器：Top-k Softmax Router
# ─────────────────────────────────────────────

class TopKRouter(nn.Module):
    """
    Top-k 路由器：为每个 token 选择 top_k 个专家并计算权重。

    工作流程：
      1. Linear 将 token 表示映射到专家 logit：[BT, E]
      2. Top-k 选出得分最高的 k 个专家索引
      3. Softmax 将选中的 k 个 logit 归一化为权重

    注意：Softmax 只在选中的 top-k 个专家上做，
    未选中的专家直接忽略（稀疏激活）。
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        """
        参数:
            hidden_size:  输入维度（与 LLM hidden_size 相同）
            num_experts:  总专家数量 E
            top_k:        每个 token 激活的专家数量 k
        """
        super().__init__()
        self.num_experts = num_experts
        self.top_k       = top_k
        # 路由打分矩阵：H → E（轻量，参数量少）
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        参数:
            x: [BT, H] 展平后的 token 表示

        返回:
            weights:       [BT, top_k] 每个选中专家的权重（归一化）
            indices:       [BT, top_k] 每个选中专家的索引
            router_logits: [BT, E]     全部专家的 logit（用于计算 aux_loss）
        """
        logits = self.gate(x)  # [BT, E]，每个 token 对所有专家的打分

        # 选出 top_k 个专家（得分最高的 k 个）
        topk_w, topk_i = torch.topk(logits, self.top_k, dim=-1)
        # 只对选中的 k 个做 softmax（保证权重和为 1）
        weights = F.softmax(topk_w, dim=-1)  # [BT, top_k]

        return weights, topk_i, logits  # 同时返回完整 logits 用于 aux_loss


# ─────────────────────────────────────────────
# MoE FFN 层
# ─────────────────────────────────────────────

class MoEFFN(nn.Module):
    """
    Top-k 混合专家 FFN 层（稀疏 MoE）。

    输入 [B, T, H]，输出 [B, T, H] 和辅助 loss scalar。

    计算流程：
      1. 展平为 [BT, H]
      2. Router 为每个 token 选 top_k 专家，输出权重和索引
      3. 对每个 token，将其路由到对应专家，加权求和输出
      4. reshape 回 [B, T, H]
      5. 计算负载均衡 aux_loss

    aux_loss 的目的：
      如果没有约束，路由器可能倾向于始终选择少数"强专家"，
      导致其他专家从未被训练（"collapse"问题）。
      aux_loss 惩罚不均衡分配，鼓励所有专家被均匀使用。
    """

    def __init__(
        self,
        hidden_size:       int,
        intermediate_size: int,
        num_experts:       int   = 4,
        top_k:             int   = 2,
        aux_loss_coef:     float = 0.01,
    ):
        """
        参数:
            hidden_size:       隐藏层维度 H
            intermediate_size: 每个专家的 FFN 中间维度 I
            num_experts:       总专家数量 E（建议 4~8 适合小模型）
            top_k:             每 token 激活专家数 k（建议 k=2，平衡效率和效果）
            aux_loss_coef:     负载均衡 loss 系数（通常 0.01）
        """
        super().__init__()
        self.num_experts   = num_experts
        self.top_k         = top_k
        self.aux_loss_coef = aux_loss_coef

        # E 个独立专家（每个都有自己的 gate/up/down 权重）
        self.experts = nn.ModuleList([
            ExpertFFN(hidden_size, intermediate_size)
            for _ in range(num_experts)
        ])
        # 路由器
        self.router = TopKRouter(hidden_size, num_experts, top_k)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            x: [B, T, H] 输入隐状态

        返回:
            (output, aux_loss)
            - output:   [B, T, H] MoE 输出
            - aux_loss: scalar，负载均衡辅助 loss（训练时加入总 loss）
        """
        B, T, H = x.shape
        flat = x.view(-1, H)  # 展平为 [BT, H]

        # 路由：weights [BT, k], indices [BT, k], logits [BT, E]
        weights, indices, router_logits = self.router(flat)

        # 初始化输出为零，按专家逐步累加
        out = torch.zeros_like(flat)  # [BT, H]

        # 遍历 top_k 次（每次处理一个专家槽）
        for k in range(self.top_k):
            idx = indices[:, k]   # [BT] 第 k 槽选中的专家索引
            w   = weights[:, k]   # [BT] 第 k 槽的权重

            # 遍历每个专家，只处理路由到它的 token
            for e in range(self.num_experts):
                mask = (idx == e)  # 哪些 token 被路由到专家 e
                if mask.any():
                    # 只对被路由的 token 调用专家 e
                    expert_in  = flat[mask]           # [n_e, H]
                    expert_out = self.experts[e](expert_in)  # [n_e, H]
                    # 加权累加：weight * expert_output
                    out[mask] += w[mask].unsqueeze(-1) * expert_out

        # 计算负载均衡辅助 loss
        router_probs = F.softmax(router_logits, dim=-1)  # [BT, E]
        aux_loss = self._load_balance_loss(router_probs, indices)

        return out.view(B, T, H), aux_loss

    def _load_balance_loss(
        self,
        router_probs: torch.Tensor,  # [BT, E] 路由概率
        indices: torch.Tensor,       # [BT, top_k] 选中专家索引
    ) -> torch.Tensor:
        """
        Switch Transformer 风格的负载均衡辅助 loss。

        公式：aux_loss = coef × E × Σ_i (f_i × p_i)
          - f_i: 第 i 个专家处理的 token 比例（实际负载）
          - p_i: 路由器分配给第 i 个专家的平均概率（预期负载）
          - 最小化 f_i × p_i 使得 f 和 p 都趋向均匀分布

        参数:
            router_probs: [BT, E]，全部专家的归一化路由概率
            indices:      [BT, top_k]，top-k 选中的专家索引

        返回:
            scalar tensor，负载均衡 loss 值
        """
        BT, E = router_probs.shape

        # f_i：专家 i 实际被选中的 token 比例（用 top-1 计算负载统计）
        one_hot = torch.zeros(BT, E, device=router_probs.device)
        one_hot.scatter_(1, indices[:, :1], 1.0)  # 只统计 top-1 专家
        f_i = one_hot.mean(dim=0)   # [E] 每个专家的实际选中比例

        # p_i：路由器对专家 i 的平均概率（期望选中比例）
        p_i = router_probs.mean(dim=0)  # [E]

        # aux_loss = coef × E × Σ_i (f_i × p_i)
        # 如果负载均衡，f_i ≈ 1/E，p_i ≈ 1/E，loss ≈ coef × E × 1/E = coef（恒定值）
        # 如果某专家被过多选中，f_i 大且 p_i 大，二者乘积导致 loss 升高
        return self.aux_loss_coef * E * (f_i * p_i).sum()


# ─────────────────────────────────────────────
# Smoke Test
# ─────────────────────────────────────────────

def _smoke_test():
    """
    测试 MoE FFN 层的基本功能：
      1. 输出形状正确
      2. aux_loss 是正标量
      3. 梯度能正常反传
    """
    B, T, H = 2, 8, 64
    # 4 个专家，每次激活 2 个
    moe = MoEFFN(H, H * 4, num_experts=4, top_k=2, aux_loss_coef=0.01)

    x = torch.randn(B, T, H, requires_grad=True)
    out, aux = moe(x)

    assert out.shape == (B, T, H), f"输出形状错误: {out.shape}"
    assert aux.item() >= 0, f"aux_loss 应为非负数: {aux.item()}"

    # 测试梯度
    total_loss = out.sum() + aux
    total_loss.backward()
    assert x.grad is not None, "输入梯度为 None"

    logger.info(f"MoE smoke test 通过，out={out.shape}，"
                f"aux_loss={aux.item():.4f}，"
                f"专家数={4}，top_k={2}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _smoke_test()
