"""
llm_from0/attention.py
Grouped Query Attention (GQA)，支持 KV Cache、Flash Attention、因果掩码。

## 注意力机制演化
  - MHA（Multi-Head Attention）：Nh 个 Q head，Nh 个 K/V head（对称）
    显存和计算量均为 O(Nh)
  - MQA（Multi-Query Attention）：Nh 个 Q head，1 个 K/V head（共享）
    K/V 显存减少 Nh 倍，但模型表达力下降
  - GQA（Grouped Query Attention）：Nh 个 Q head，Nkv 个 K/V head（分组）
    平衡了 MHA 的表达力和 MQA 的效率（LLaMA2/3、Gemma 均采用此方案）

## 本实现特性
  - 默认使用 PyTorch 2.0 的 F.scaled_dot_product_attention（SDPA）
    在 CUDA 上自动调用 Flash Attention 内核，显著降低显存和提速
  - 支持 KV Cache（增量推理）：预分配 [B, Nkv, max_seq, head_dim] 的缓冲区
  - GQA 通过 repeat_interleave 将 K/V 复制到 Nh 份，无需修改注意力计算逻辑

## 参数量估算（每层）
  Q_proj: H × H
  K_proj: H × (Nkv × head_dim) = H × (Nkv / Nh × H)
  V_proj: 同 K_proj
  O_proj: H × H
  总计约 H² × (2 + 2×Nkv/Nh)，GQA 比 MHA 节省 2×(1-Nkv/Nh)×H² 参数
"""
import logging
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .position_encoding import RotaryEmbedding, apply_rotary_emb, build_rope

logger = logging.getLogger("llm_from0")


# ─────────────────────────────────────────────
# KV Cache（增量推理缓冲区）
# ─────────────────────────────────────────────

class KVCache:
    """
    增量推理用的 Key-Value 缓存。

    原理：自回归生成时，每步只新增一个 token，
    历史 token 的 K/V 值可以缓存避免重复计算。

    数据结构：
      self.k: shape [max_batch, num_kv_heads, max_seq, head_dim]
      self.v: shape [max_batch, num_kv_heads, max_seq, head_dim]
      self.cur_len: 当前已缓存的 token 数

    使用方式：
      1. 推理开始前调用 reset() 清空缓存
      2. 每步 forward 后，新的 K/V 通过 update() 写入缓存
      3. update() 返回完整的历史 K/V（含历史 + 当前步）

    注意：cur_len 用于追踪写入位置，也作为当前步的位置偏移（用于 RoPE）
    """

    def __init__(
        self,
        max_batch: int,
        max_seq: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        """
        预分配 KV 缓冲区（固定大小）。

        参数:
            max_batch:    最大 batch size
            max_seq:      最大序列长度（通常 = max_seq_len）
            num_kv_heads: KV head 数（GQA 下 Nkv <= Nh）
            head_dim:     每个 head 的维度 = hidden_size / num_heads
            device:       计算设备
            dtype:        数据类型（与模型精度一致）
        """
        # 预分配为全零，后续增量写入
        self.k = torch.zeros(max_batch, num_kv_heads, max_seq, head_dim,
                             device=device, dtype=dtype)
        self.v = torch.zeros(max_batch, num_kv_heads, max_seq, head_dim,
                             device=device, dtype=dtype)
        self.cur_len = 0  # 当前已写入的 token 位置（下一次写入的起始索引）

    def update(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将当前步新增的 K/V 写入缓存，返回完整的历史 K/V。

        参数:
            k: 当前步的 Key，shape [B, Nkv, T_new, head_dim]
            v: 当前步的 Value，shape [B, Nkv, T_new, head_dim]

        返回:
            (k_hist, v_hist): 历史 + 当前步的完整 K/V
            shape [B, Nkv, cur_len+T_new, head_dim]
        """
        T = k.size(2)  # 当前步新增的 token 数（推理时通常 = 1）
        # 写入 [cur_len, cur_len+T) 范围
        self.k[:k.size(0), :, self.cur_len:self.cur_len + T, :] = k
        self.v[:v.size(0), :, self.cur_len:self.cur_len + T, :] = v
        self.cur_len += T
        # 返回 [0, cur_len) 范围的完整历史
        return (self.k[:k.size(0), :, :self.cur_len, :],
                self.v[:v.size(0), :, :self.cur_len, :])

    def reset(self):
        """重置缓存（新一轮推理前调用）"""
        self.k.zero_()
        self.v.zero_()
        self.cur_len = 0


# ─────────────────────────────────────────────
# Grouped Query Attention (GQA)
# ─────────────────────────────────────────────

class GroupedQueryAttention(nn.Module):
    """
    分组查询注意力（GQA）。

    当 num_kv_heads == num_heads 时，退化为标准多头注意力（MHA）。
    当 num_kv_heads == 1 时，退化为多查询注意力（MQA）。

    核心思想：
      Q head 数 Nh > KV head 数 Nkv，每组 (Nh/Nkv) 个 Q head 共享同一对 K/V head。
      推理时 K/V cache 的大小是 MHA 的 Nkv/Nh 倍，显著降低内存占用。

    模块结构：
      q_proj: Linear(H, Nh * head_dim)      → Q 投影
      k_proj: Linear(H, Nkv * head_dim)     → K 投影（参数少）
      v_proj: Linear(H, Nkv * head_dim)     → V 投影（参数少）
      o_proj: Linear(H, H)                  → 输出投影
      rope:   RotaryEmbedding               → 位置编码

    参数:
        hidden_size:   模型隐藏层维度 H
        num_heads:     Q head 数 Nh
        num_kv_heads:  KV head 数 Nkv（必须整除 Nh）
        max_seq_len:   最大序列长度（用于 RoPE 预计算）
        dropout:       注意力权重的 Dropout 概率
        rope_theta:    RoPE 基础频率 θ
        rope_scaling:  NTK-aware 外推倍率（None=关闭）
        use_flash:     是否启用 Flash Attention（F.scaled_dot_product_attention）
    """

    def __init__(
        self,
        hidden_size:  int,
        num_heads:    int,
        num_kv_heads: int,
        max_seq_len:  int   = 2048,
        dropout:      float = 0.0,
        rope_theta:   float = 10000.0,
        rope_scaling: Optional[float] = None,
        use_flash:    bool  = True,
    ):
        super().__init__()
        assert hidden_size % num_heads == 0, \
            f"hidden_size({hidden_size}) 必须能被 num_heads({num_heads}) 整除"
        assert num_heads % num_kv_heads == 0, \
            f"num_heads({num_heads}) 必须能被 num_kv_heads({num_kv_heads}) 整除"

        self.num_heads    = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim     = hidden_size // num_heads
        # GQA 分组数：每 groups 个 Q head 共享 1 对 KV head
        self.groups       = num_heads // num_kv_heads
        # 注意力缩放因子 1/sqrt(head_dim)（防止 softmax 饱和）
        self.scale        = self.head_dim ** -0.5
        self.dropout_p    = dropout
        # 判断是否可以使用 Flash Attention（需要 PyTorch 2.0+）
        self.use_flash    = use_flash and hasattr(F, "scaled_dot_product_attention")

        # ── 投影层（无 bias，节省参数和显存）────────
        self.q_proj = nn.Linear(hidden_size, num_heads    * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # ── RoPE 位置编码 ─────────────────────────
        self.rope = build_rope(self.head_dim, max_seq_len, rope_theta, rope_scaling)

    def forward(
        self,
        hidden_states: torch.Tensor,              # [B, T, H] 输入隐状态
        attention_mask: Optional[torch.Tensor] = None,  # [B, 1, T, T_kv] 可选外部 mask
        past_kv: Optional[KVCache] = None,        # 增量推理的历史 KV 缓存
        use_cache: bool = False,                  # 是否更新并返回 KV cache
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        """
        参数:
            hidden_states:  [B, T, H]，当前步的隐藏状态
            attention_mask: [B, 1, T, T_kv]，None 时使用因果 mask（causal）
            past_kv:        历史 KV cache（训练时 None，推理时传入）
            use_cache:      True = 更新并返回 KV cache（推理用）

        返回:
            (attn_output, past_kv_updated)
            - attn_output: [B, T, H]
            - past_kv_updated: 更新后的 KV cache（use_cache=False 时为 None）
        """
        B, T, _ = hidden_states.shape

        # ── Q/K/V 投影 + reshape ─────────────────
        # 投影后 reshape 为多头格式，并转置为 [B, heads, T, head_dim]
        q = (self.q_proj(hidden_states)
             .view(B, T, self.num_heads,    self.head_dim)
             .transpose(1, 2))  # [B, Nh, T, D]
        k = (self.k_proj(hidden_states)
             .view(B, T, self.num_kv_heads, self.head_dim)
             .transpose(1, 2))  # [B, Nkv, T, D]
        v = (self.v_proj(hidden_states)
             .view(B, T, self.num_kv_heads, self.head_dim)
             .transpose(1, 2))  # [B, Nkv, T, D]

        # ── RoPE 位置编码 ─────────────────────────
        # start = 历史缓存长度（推理时 token 的绝对位置从 start 开始）
        start = past_kv.cur_len if past_kv is not None else 0
        # 获取 [0, start+T) 范围的 cos/sin，然后切片取 [start, start+T)
        cos, sin = self.rope.get_cos_sin(start + T, q.device, q.dtype)
        cos_t = cos[start:start + T]  # 当前步的位置 cos，shape [T, D]
        sin_t = sin[start:start + T]  # 当前步的位置 sin，shape [T, D]
        q, k = apply_rotary_emb(q, k, cos_t, sin_t)  # 旋转 Q 和 K

        # ── KV Cache 更新 ─────────────────────────
        if past_kv is not None:
            # update 写入新的 K/V，并返回历史 + 当前的完整 K/V
            k, v = past_kv.update(k, v)
            # 此时 k/v 的序列维度 = cur_len + T（包含历史）

        # ── GQA：扩展 KV head 到 Q head 数 ────────
        if self.groups > 1:
            # 每个 KV head 重复 groups 次，与对应的 Q head 组匹配
            # [B, Nkv, T_kv, D] → [B, Nkv*groups, T_kv, D] = [B, Nh, T_kv, D]
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        # ── 注意力计算 ────────────────────────────
        if self.use_flash:
            # PyTorch 2.0+ 的 F.scaled_dot_product_attention：
            #   - 在 CUDA 上自动选择 Flash Attention 内核
            #   - is_causal=True 等效于因果下三角 mask（不需要显式构造）
            #   - 支持 dropout（训练时），推理时自动关闭
            drop_p = self.dropout_p if self.training else 0.0
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,          # None 时由 is_causal 控制
                dropout_p=drop_p,
                is_causal=(attention_mask is None),  # 无外部 mask 时使用自动因果 mask
            )
        else:
            # 手动实现（for Apple MPS / 调试 / 理解原理）
            # 计算注意力分数：[B, Nh, T, T_kv]
            attn_w = torch.matmul(q, k.transpose(-2, -1)) * self.scale

            if attention_mask is not None:
                # 外部提供的 mask（通常是 additive mask，-inf 位置被忽略）
                attn_w = attn_w + attention_mask
            else:
                # 自动构造因果下三角 mask（只能看到自身及左边的位置）
                # 支持 KV Cache 场景：diagonal 偏移量 = T_kv - T
                T_kv = k.size(2)  # KV 序列长度（含历史）
                causal = torch.full((T, T_kv), float("-inf"),
                                    device=q.device, dtype=q.dtype)
                # triu 上三角填 -inf，使得第 i 行只有 j <= i + offset 的位置有效
                causal = causal.triu(diagonal=T_kv - T + 1)
                attn_w = attn_w + causal

            # Softmax：用 float32 保证数值稳定，再转回输入精度
            attn_w = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(q.dtype)

            if self.training and self.dropout_p > 0:
                attn_w = F.dropout(attn_w, p=self.dropout_p)

            # 加权求和：[B, Nh, T, T_kv] × [B, Nh, T_kv, D] → [B, Nh, T, D]
            attn_out = torch.matmul(attn_w, v)

        # ── 输出投影 ─────────────────────────────
        # [B, Nh, T, D] → [B, T, Nh*D] = [B, T, H]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        out = self.o_proj(attn_out)

        # 返回注意力输出和（可选的）更新后的 KV cache
        return out, past_kv if use_cache else None


# ─────────────────────────────────────────────
# Smoke Test
# ─────────────────────────────────────────────

def _smoke_test():
    """
    测试 GQA 的基本功能：
      1. 正常前向传播，输出形状正确
      2. KV Cache 增量推理（两步，结果形状一致）
    """
    B, T, H = 2, 16, 256
    # 创建 GQA 模块：8 Q heads，4 KV heads（groups=2）
    attn = GroupedQueryAttention(H, num_heads=8, num_kv_heads=4, max_seq_len=64)

    # 正常训练前向
    x = torch.randn(B, T, H)
    out, _ = attn(x)
    assert out.shape == (B, T, H), f"输出形状错误: {out.shape}"
    logger.info(f"GQA smoke test 通过，输出: {out.shape}")

    # KV Cache 增量推理测试
    # head_dim = H / num_heads = 256 / 8 = 32
    cache = KVCache(B, max_seq=64, num_kv_heads=4, head_dim=H//8,
                    device=x.device, dtype=x.dtype)

    # 第一步：处理前 8 个 token（prefill 阶段）
    out1, _ = attn(x[:, :8], past_kv=cache, use_cache=True)
    assert out1.shape == (B, 8, H)
    assert cache.cur_len == 8, f"cur_len 应为 8，实际: {cache.cur_len}"

    # 第二步：处理后 8 个 token（decode 阶段）
    out2, _ = attn(x[:, 8:], past_kv=cache, use_cache=True)
    assert out2.shape == (B, 8, H)
    assert cache.cur_len == 16, f"cur_len 应为 16，实际: {cache.cur_len}"

    logger.info(f"KV Cache 测试通过，cur_len={cache.cur_len}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _smoke_test()
