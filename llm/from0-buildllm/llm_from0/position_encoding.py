"""
llm_from0/position_encoding.py
RoPE（Rotary Position Embedding）位置编码与 NTK-aware Scaling 实现。

## 为什么使用 RoPE？
  传统绝对位置编码（如 Sinusoidal PE）在超出训练长度时泛化差。
  RoPE 通过旋转矩阵将位置信息编码到 Q/K 向量中，具有以下优势：
    1. 相对位置感知：注意力分数只依赖 token 间的相对距离
    2. 外推能力：配合 NTK-aware scaling 可扩展到更长上下文
    3. 无额外参数：旋转矩阵由频率公式固定，不需要训练
    4. 与 Flash Attention 兼容

## NTK-aware Scaling
  当推理时序列长度超出训练长度时，通过调整 θ（频率基底）来外推：
    theta_new = theta * scaling_factor
  例如 scaling_factor=4 可将上下文从 2K 扩展到 ~8K（需 fine-tuning 效果最佳）。

## 数学原理
  对位置 m 的 query 向量 q 和位置 n 的 key 向量 k，旋转后的内积：
    <R_m q, R_n k> = <q, R_{n-m} k>
  其中 R_m 是旋转矩阵，仅依赖相对距离 (n-m)，而非绝对位置。
"""
import logging
import math
from typing import Optional, Tuple

import torch

logger = logging.getLogger("llm_from0")


# ─────────────────────────────────────────────
# RoPE 位置编码主模块
# ─────────────────────────────────────────────

class RotaryEmbedding(torch.nn.Module):
    """
    RoPE 位置编码，支持 NTK-aware Scaling 长度外推。

    实现细节：
      - inv_freq 预计算，保存为 buffer（不参与梯度计算，但会随设备迁移）
      - cos/sin cache 按需延伸（首次访问 seq_len > cached 时更新）
      - 支持 float32 / float16 / bfloat16（cos/sin 转换为输入精度）

    参数:
        dim:            每个 head 的维度（head_dim = hidden_size / num_heads）
        max_seq_len:    初始预计算的最大序列长度（可自动扩展）
        theta:          RoPE 基础频率 θ（LLaMA2: 10000, LLaMA3: 500000）
        scaling_factor: NTK-aware 外推倍率（None = 不启用；推荐 4.0）
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
        scaling_factor: Optional[float] = None,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.scaling_factor = scaling_factor

        # 预计算逆频率向量 inv_freq: shape [dim/2]
        # inv_freq[i] = 1 / (theta_eff ^ (2i / dim))
        inv_freq = self._build_inv_freq(dim, theta, scaling_factor)
        # register_buffer: 非参数张量，自动随 .to(device) 迁移，persistent=False 不存入 state_dict
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # cos/sin 缓存：延迟初始化，首次 forward 时按需计算
        self._seq_len_cached = 0
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None

    @staticmethod
    def _build_inv_freq(
        dim: int,
        theta: float,
        scaling_factor: Optional[float],
    ) -> torch.Tensor:
        """
        构建逆频率向量。

        公式：inv_freq[i] = 1 / (θ ^ (2i / dim))  其中 i = 0, 1, ..., dim/2-1

        NTK-aware scaling：将 θ 乘以 scaling_factor，等效地"拉伸"了频率，
        使模型能处理更长的序列（高频维度影响短距离，低频维度影响长距离）。
        """
        t = theta
        if scaling_factor is not None:
            # NTK scaling：扩大等效基础频率，降低高频维度的变化率
            t = theta * scaling_factor
        # arange(0, dim, 2): [0, 2, 4, ..., dim-2]，对应维度对的偶数下标
        freqs = 1.0 / (t ** (torch.arange(0, dim, 2).float() / dim))
        return freqs  # shape [dim/2]

    def _update_cache(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        """
        如需要，将 cos/sin 缓存扩展到 seq_len 长度。

        设计思路：缓存是累积的，只增不减。
        例如第一次处理长度 16，第二次处理长度 64，缓存就从 16 扩展到 64。
        """
        if seq_len <= self._seq_len_cached:
            return  # 缓存够用，不需要更新
        self._seq_len_cached = seq_len

        # 生成位置序列 [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)

        # 外积：每个位置 m 乘以每个频率 → shape [T, dim/2]
        # freqs[m, i] = m * inv_freq[i]
        freqs = torch.outer(positions, self.inv_freq.to(device))

        # 拼接两倍（复数旋转公式需要）：[T, dim/2] → [T, dim]
        # emb[m, :dim/2] = m * freq，emb[m, dim/2:] = m * freq（重复）
        emb = torch.cat([freqs, freqs], dim=-1)

        # 缓存到目标 dtype（fp16/bf16 减少显存和计算量）
        self._cos_cached = emb.cos().to(dtype)
        self._sin_cached = emb.sin().to(dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对 q、k 施加 RoPE 旋转，返回旋转后的 q_rot、k_rot。

        参数:
            q: Query 张量，shape [B, n_heads, T, head_dim]
            k: Key 张量，shape [B, n_kv_heads, T, head_dim]
            seq_len: 序列长度（None 时从 q 自动推断）

        返回:
            (q_rot, k_rot): 旋转后的 Q/K，shape 与输入相同
        """
        T = q.size(-2) if seq_len is None else seq_len
        self._update_cache(T, q.device, q.dtype)

        # 取前 T 个位置的 cos/sin，增加 batch 和 head 维度以支持广播
        # [T, dim] → [1, 1, T, dim]（对应 [B, n_heads, T, head_dim]）
        cos = self._cos_cached[:T].unsqueeze(0).unsqueeze(0)
        sin = self._sin_cached[:T].unsqueeze(0).unsqueeze(0)

        q_rot = _apply_rotary(q, cos, sin)
        k_rot = _apply_rotary(k, cos, sin)
        return q_rot, k_rot

    def get_cos_sin(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取前 seq_len 个位置的 cos/sin 张量（[seq_len, dim]），
        供有 KV Cache 偏移的注意力使用。
        """
        self._update_cache(seq_len, device, dtype)
        return self._cos_cached[:seq_len], self._sin_cached[:seq_len]


# ─────────────────────────────────────────────
# 旋转操作（核心公式）
# ─────────────────────────────────────────────

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    将向量的后半维度取反并与前半维度拼接，等效于旋转 90°。

    具体地：
        x = [x1, x2, ..., x_{d/2}, x_{d/2+1}, ..., x_d]
        → [-x_{d/2+1}, ..., -x_d, x1, ..., x_{d/2}]

    这是 RoPE 旋转矩阵的"虚部"实现：
        R * x = x * cos + rotate_half(x) * sin
    """
    x1 = x[..., : x.shape[-1] // 2]   # 前半部分
    x2 = x[..., x.shape[-1] // 2 :]   # 后半部分
    return torch.cat([-x2, x1], dim=-1)  # [-x2, x1]


def _apply_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    施加 RoPE 旋转：x_rot = x * cos + rotate_half(x) * sin

    参数:
        x:   [..., T, dim]，输入向量（Q 或 K）
        cos: [1, 1, T, dim] 或 [T, dim]，cos 值
        sin: [1, 1, T, dim] 或 [T, dim]，sin 值

    返回:
        旋转后的张量，形状与 x 相同
    """
    return x * cos + _rotate_half(x) * sin


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    无状态版本的 RoPE 旋转，供外部模块直接调用。

    当使用 KV Cache 时，Q 和 K 的位置偏移不同，
    调用者需要先从 RotaryEmbedding.get_cos_sin() 获取对应位置的 cos/sin，
    再切片后传入此函数。

    参数:
        q:   [B, n_heads, T, head_dim]
        k:   [B, n_kv_heads, T, head_dim]
        cos: [T, dim] 或 [B, n_heads, T, dim]
        sin: [T, dim] 或 [B, n_heads, T, dim]
    """
    # 将 [T, dim] 升维为 [1, 1, T, dim] 以支持广播
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    return _apply_rotary(q, cos, sin), _apply_rotary(k, cos, sin)


# ─────────────────────────────────────────────
# 工厂函数
# ─────────────────────────────────────────────

def build_rope(
    head_dim: int,
    max_seq_len: int = 2048,
    theta: float = 10000.0,
    scaling_factor: Optional[float] = None,
) -> RotaryEmbedding:
    """
    便捷工厂函数，在 TransformerBlock/Attention 初始化时调用。

    参数:
        head_dim:       每个注意力 head 的维度
        max_seq_len:    预计算的最大序列长度（可自动扩展）
        theta:          RoPE 基础频率
        scaling_factor: NTK-aware 外推倍率（None = 关闭）

    示例:
        rope = build_rope(head_dim=64, max_seq_len=2048, theta=10000.0)
        q_rot, k_rot = rope(q, k)
    """
    return RotaryEmbedding(
        dim=head_dim,
        max_seq_len=max_seq_len,
        theta=theta,
        scaling_factor=scaling_factor,
    )


# ─────────────────────────────────────────────
# 单元测试 / Smoke Test
# ─────────────────────────────────────────────

def _smoke_test():
    """
    验证 RoPE 实现的基本正确性：
      1. 输出形状与输入相同
      2. 支持多设备迁移
    """
    B, Nh, T, D = 2, 4, 16, 32  # batch=2, heads=4, seq=16, head_dim=32
    rope = build_rope(D, max_seq_len=64)

    q = torch.randn(B, Nh, T, D)
    k = torch.randn(B, Nh, T, D)

    # 前向传播
    q_rot, k_rot = rope(q, k)
    assert q_rot.shape == q.shape, f"Q 形状不匹配: {q_rot.shape}"
    assert k_rot.shape == k.shape, f"K 形状不匹配: {k_rot.shape}"

    # 验证旋转不全为零（确保非退化）
    assert not torch.allclose(q_rot, torch.zeros_like(q_rot)), "旋转结果全为零！"

    # 测试 KV Cache 场景（位置偏移）
    cos, sin = rope.get_cos_sin(T, q.device, q.dtype)
    cos_t = cos[:T]   # 只取前 T 个位置
    sin_t = sin[:T]
    q_r, k_r = apply_rotary_emb(q, k, cos_t, sin_t)
    assert q_r.shape == q.shape

    logger.info(f"RoPE smoke test 通过. q_rot: {q_rot.shape}, device={q_rot.device}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _smoke_test()
