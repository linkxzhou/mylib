"""
llm_from0/transformer.py
Decoder-only LLM 主体：RMSNorm、SwiGLU FFN、TransformerBlock、LLM 完整实现。

## 模型架构
  LLM 采用 GPT/LLaMA 风格的 Decoder-only Transformer：

  输入 token ids
      ↓  Embedding（词嵌入）
      ↓  L × TransformerBlock：
            ├── Pre-norm（RMSNorm）
            ├── GQA 自注意力（RoPE + KV Cache）
            ├── 残差连接
            ├── Pre-norm（RMSNorm）
            ├── SwiGLU FFN（或 MoE FFN）
            └── 残差连接
      ↓  Final RMSNorm
      ↓  LM Head（linear，可与 embedding 共享权重）
  输出 logits → cross-entropy loss / 采样生成

## 关键设计选择
  - Pre-norm（而非 Post-norm）：训练更稳定，LLaMA 系列均采用
  - RMSNorm（而非 LayerNorm）：无 mean 减法，更快，效果相当
  - SwiGLU（而非 GELU FFN）：PaLM/LLaMA 证明效果更好，已成新标准
  - 权重绑定（tie_word_embeddings=True）：embedding 和 lm_head 共享参数，
    节省 V×H 参数（约 100M 词表下省 50M+ 参数）

## 推理优化
  - KV Cache：增量推理避免重复计算历史 K/V
  - Flash Attention：通过 F.scaled_dot_product_attention 自动启用
  - 多种采样策略：temperature / top-k / top-p / repetition penalty
"""
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import GroupedQueryAttention, KVCache
from .model_config import LLMConfig
from .moe import MoEFFN

logger = logging.getLogger("llm_from0")


# ─────────────────────────────────────────────
# RMSNorm（Root Mean Square Normalization）
# ─────────────────────────────────────────────

class RMSNorm(nn.Module):
    """
    RMSNorm：比 LayerNorm 更简洁的归一化，去掉了均值减法。

    公式：
        RMSNorm(x) = x / RMS(x) * γ
        其中 RMS(x) = sqrt(mean(x²) + eps)

    优势：
      - 无需计算均值，速度更快
      - LLaMA 系列实验证明效果与 LayerNorm 相当
      - 梯度更稳定（特别是在深层网络中）

    实现细节：
      - 内部用 float32 计算（防止 fp16/bf16 溢出）
      - 输出转回输入精度（保持 dtype 一致性）
      - γ（weight）初始化为 1（恒等变换）

    参数:
        hidden_size: 需要归一化的维度大小
        eps:         数值稳定性 epsilon（防止除零，默认 1e-5）
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        # 可学习的缩放参数 γ（shape: [hidden_size]，初始为 1）
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: [..., hidden_size] 输入张量（任意前缀 batch 维度）

        返回:
            归一化后的张量，形状与输入相同，dtype 与输入一致
        """
        dtype = x.dtype
        x = x.float()  # 转 float32 保证数值稳定

        # RMS = sqrt(mean(x²) + eps)，使用 rsqrt（倒数平方根）更高效
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        # 乘以可学习缩放参数，转回原始 dtype
        return (norm * self.weight.float()).to(dtype)


# ─────────────────────────────────────────────
# SwiGLU FFN（密集前馈网络）
# ─────────────────────────────────────────────

class SwiGLUFFN(nn.Module):
    """
    SwiGLU 激活的前馈网络（密集版，非 MoE）。

    SwiGLU 公式：
        FFN(x) = down( silu(gate(x)) * up(x) )

    其中：
        gate(x) = x @ W_gate    （H → I）
        up(x)   = x @ W_up      （H → I）
        silu(z) = z * sigmoid(z) （Swish 激活函数）
        down(y) = y @ W_down    （I → H）

    相比 ReLU FFN 的优势：
      - 门控机制（gating）提升表达能力
      - SiLU（Swish）比 ReLU 更平滑，梯度更流畅
      - PaLM、LLaMA 系列均采用此激活

    参数量（无 bias）：H×I + H×I + I×H = I×(2H + H) = 3×H×I

    参数:
        hidden_size:       输入/输出维度 H
        intermediate_size: 中间维度 I（SwiGLU 通常为 8/3×H，实际上比 GELU FFN 的 4H 少）
        dropout:           FFN 输出的 Dropout 概率
    """

    def __init__(self, hidden_size: int, intermediate_size: int, dropout: float = 0.0):
        super().__init__()
        # 门控投影：H → I
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        # 上投影：H → I（与 gate 输出逐元素相乘）
        self.up   = nn.Linear(hidden_size, intermediate_size, bias=False)
        # 下投影：I → H（输出）
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)
        # Dropout（训练正则化，SFT 阶段可设较小值）
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """SwiGLU：down(dropout(silu(gate(x)) * up(x)))"""
        return self.down(self.drop(F.silu(self.gate(x)) * self.up(x)))


# ─────────────────────────────────────────────
# TransformerBlock（单层）
# ─────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    单个 Transformer 解码器层（Pre-norm 架构）。

    结构：
      x → RMSNorm → GQA → + → RMSNorm → FFN → + → output
           (ln1)    (残差↑)    (ln2)    (残差↑)

    Pre-norm vs Post-norm：
      Pre-norm（本实现）：归一化在子层前，训练更稳定，不易梯度爆炸
      Post-norm（原始 Transformer）：归一化在子层后，可能需要 warm-up 和 LR 调整

    FFN 可以是：
      - SwiGLUFFN（默认，密集，简单高效）
      - MoEFFN（混合专家，启用 config.use_moe=True 时使用）
    """

    def __init__(self, config: LLMConfig):
        super().__init__()
        # ── 自注意力模块（GQA）─────────────────────
        self.attn = GroupedQueryAttention(
            hidden_size  = config.hidden_size,
            num_heads    = config.num_heads,
            num_kv_heads = config.num_kv_heads,
            max_seq_len  = config.max_seq_len,
            dropout      = config.dropout,
            rope_theta   = config.rope_theta,
            rope_scaling = config.rope_scaling,
        )
        # ── FFN 模块（密集 or MoE）─────────────────
        if config.use_moe:
            # MoE FFN：多专家稀疏激活
            self.ffn = MoEFFN(
                config.hidden_size,
                config.intermediate_size,
                config.num_experts,
                config.top_k_experts,
            )
        else:
            # 标准密集 SwiGLU FFN
            self.ffn = SwiGLUFFN(
                config.hidden_size,
                config.intermediate_size,
                config.dropout,
            )
        # ── 两个 Pre-norm（RMSNorm）────────────────
        self.ln1 = RMSNorm(config.hidden_size, config.norm_eps)  # 注意力前归一化
        self.ln2 = RMSNorm(config.hidden_size, config.norm_eps)  # FFN 前归一化
        self.use_moe = config.use_moe  # 标志位，用于 forward 判断

    def forward(
        self,
        x: torch.Tensor,                           # [B, T, H] 输入隐状态
        attention_mask: Optional[torch.Tensor] = None,  # 可选注意力掩码
        past_kv: Optional[KVCache] = None,         # 推理用 KV cache
        use_cache: bool = False,                    # 是否更新 KV cache
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[KVCache]]:
        """
        返回:
            (output, aux_loss, new_kv)
            - output:   [B, T, H] 当前层输出
            - aux_loss: MoE 的负载均衡 loss（非 MoE 时为 None）
            - new_kv:   更新后的 KV cache（use_cache=False 时为 None）
        """
        # ── 自注意力（Pre-norm + 残差）────────────
        attn_out, new_kv = self.attn(
            self.ln1(x),          # 先 RMSNorm，再输入注意力
            attention_mask,
            past_kv,
            use_cache,
        )
        x = x + attn_out          # 残差连接

        # ── FFN（Pre-norm + 残差）─────────────────
        if self.use_moe:
            # MoE FFN 额外返回辅助 loss
            ffn_out, aux_loss = self.ffn(self.ln2(x))
        else:
            ffn_out = self.ffn(self.ln2(x))
            aux_loss = None
        x = x + ffn_out           # 残差连接

        return x, aux_loss, new_kv


# ─────────────────────────────────────────────
# LLM 主模型
# ─────────────────────────────────────────────

class LLM(nn.Module):
    """
    Decoder-only Transformer LLM（完整模型）。

    支持：
      - 训练模式：前向传播计算 cross-entropy loss
      - 推理模式：generate() 自回归生成（支持 KV Cache、多种采样策略）
      - 保存/加载：save_pretrained / from_pretrained（HuggingFace 风格）

    参数量示例：
      tiny (128H, 2L):   ~0.5M 参数（smoke test 用）
      small-60m (512H, 8L):  ~60M 参数
      small-100m (768H, 12L): ~100M 参数（本项目目标）
    """

    def __init__(self, config: LLMConfig):
        super().__init__()
        self.config = config

        # ── 词嵌入层 ───────────────────────────────
        # 将 token id 映射为 hidden_size 维向量
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # ── L 个 Transformer 解码器层 ──────────────
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])

        # ── 最终层 RMSNorm ─────────────────────────
        # 在 lm_head 之前对隐状态归一化
        self.norm = RMSNorm(config.hidden_size, config.norm_eps)

        # ── LM Head（语言模型输出层）────────────────
        # Linear 将 hidden_size 映射到 vocab_size（对应每个词的 logit）
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # ── 权重绑定（可选）────────────────────────
        # embedding 和 lm_head 共享同一个权重矩阵，节省 V×H 参数
        # 语言学依据：输入嵌入和输出解嵌入描述同一个语义空间
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # ── 权重初始化 ─────────────────────────────
        self._init_weights()

    def _init_weights(self):
        """
        模型权重初始化：
          - Linear 和 Embedding：正态分布 N(0, 0.02)
          - bias（若存在）：初始化为 0
          - RMSNorm 的 weight（gamma）：初始化为 1（已在 RMSNorm 中完成）

        std=0.02 参考 GPT-2 的实践，适合大多数 Transformer 规模。
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,                   # [B, T] token ids
        labels: Optional[torch.Tensor] = None,     # [B, T] -100=忽略，否则计算 loss
        attention_mask: Optional[torch.Tensor] = None,  # 可选外部掩码
        past_kvs: Optional[List[KVCache]] = None,  # 每层的 KV cache（推理用）
        use_cache: bool = False,                    # 是否返回更新的 KV cache
    ) -> Dict:
        """
        LLM 前向传播。

        训练时：传入 labels，返回包含 loss 的 dict
        推理时：use_cache=True，返回包含 past_kvs 的 dict

        返回:
            dict，包含：
              "loss":     cross-entropy loss（labels=None 时为 None）
              "logits":   [B, T, V] 每个位置对应词表的未归一化分数
              "past_kvs": 更新后的 KV cache 列表（use_cache=False 时为 None）
        """
        B, T = input_ids.shape

        # ── 词嵌入 ─────────────────────────────────
        x = self.embed_tokens(input_ids)   # [B, T, H]

        # ── L 层 Transformer ───────────────────────
        aux_losses = []                    # 收集所有 MoE 层的辅助 loss
        new_kvs = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            # 传入对应层的 KV cache（训练时为 None）
            pkv = past_kvs[i] if past_kvs is not None else None
            x, aux_loss, new_kv = layer(x, attention_mask, pkv, use_cache)
            if aux_loss is not None:
                aux_losses.append(aux_loss)  # 收集 MoE aux_loss
            if use_cache:
                new_kvs.append(new_kv)

        # ── 最终归一化 ─────────────────────────────
        x = self.norm(x)  # [B, T, H]

        # ── LM Head ────────────────────────────────
        logits = self.lm_head(x)  # [B, T, V]

        # ── Loss 计算（训练时）────────────────────
        loss = None
        if labels is not None:
            # 语言模型 loss：predict next token
            # 将输入右移一位：logits[i] 用于预测 labels[i+1]
            shift_logits = logits[:, :-1, :].contiguous()  # [B, T-1, V]
            shift_labels = labels[:, 1:].contiguous()       # [B, T-1]

            # cross_entropy，ignore_index=-100 跳过 padding 和 prompt 位置
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),  # [B*(T-1), V]
                shift_labels.view(-1),                           # [B*(T-1)]
                ignore_index=-100,
            )

            # 将 MoE aux_loss 加入总 loss（加权平均）
            if aux_losses:
                loss = loss + sum(aux_losses) / len(aux_losses)

        return {"loss": loss, "logits": logits, "past_kvs": new_kvs}

    # ─────────────────────────────────────────
    # 自回归文本生成
    # ─────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,          # [B, T_prompt] 输入 prompt token ids
        max_new_tokens: int       = 128,  # 最多生成多少新 token
        temperature:    float     = 1.0,  # 采样温度（<1 更保守，>1 更随机）
        top_k:          int       = 0,    # top-k 过滤（0=不过滤）
        top_p:          float     = 0.9,  # nucleus 采样（截断累积概率 > p 的部分）
        repetition_penalty: float = 1.0, # 重复惩罚（>1 降低已出现词的概率）
        eos_token_id:   Optional[int] = None,  # 生成到此 token 时提前停止
        pad_token_id:   int       = 0,    # padding token id（目前未使用）
    ) -> torch.Tensor:
        """
        自回归生成（贪心或采样）。

        策略优先级：repetition_penalty → temperature → top_k → top_p → multinomial 采样

        参数说明：
          temperature:
            = 1.0: 不调整（原始分布）
            < 1.0: 分布更尖（更确定，生成更保守）
            > 1.0: 分布更平（更随机，生成更多样）
          top_k:
            取概率最高的 k 个词，屏蔽其他词（防止长尾低质量 token 被采样）
          top_p (Nucleus Sampling):
            按概率排序，保留累积概率 <= p 的词，屏蔽其余（平衡多样性和质量）
          repetition_penalty:
            对已生成的 token 降低 logit，减少重复文本（1.0=不惩罚）

        返回:
            torch.Tensor: [B, T_prompt + T_generated] 完整序列（含 prompt）
        """
        self.eval()   # 推理模式（关闭 dropout）
        generated = input_ids.clone()  # 当前已生成的完整序列

        past_kvs: Optional[List[KVCache]] = None  # KV cache（首次为 None）

        for _ in range(max_new_tokens):
            # 增量推理：首次传整个 prompt，之后只传最后一个新 token
            inp = generated if past_kvs is None else generated[:, -1:]

            out      = self.forward(inp, past_kvs=past_kvs, use_cache=True)
            past_kvs = out["past_kvs"]           # 更新 KV cache
            logits   = out["logits"][:, -1, :]   # 取最后位置的 logit [B, V]

            # ── 采样策略（按顺序应用）─────────────
            if repetition_penalty != 1.0:
                logits = _apply_rep_penalty(logits, generated, repetition_penalty)

            if temperature != 1.0:
                logits = logits / temperature

            if top_k > 0:
                logits = _top_k_filter(logits, top_k)

            if top_p < 1.0:
                logits = _top_p_filter(logits, top_p)

            # softmax → multinomial 采样
            probs  = F.softmax(logits, dim=-1)
            next_t = torch.multinomial(probs, num_samples=1)  # [B, 1]

            # 拼接新 token
            generated = torch.cat([generated, next_t], dim=1)

            # 全 batch 都生成了 eos 则提前停止
            if eos_token_id is not None and (next_t == eos_token_id).all():
                break

        return generated  # [B, T_prompt + T_new]

    # ─────────────────────────────────────────
    # 参数统计 / 存档 / 加载
    # ─────────────────────────────────────────

    def count_params(self) -> dict:
        """
        统计模型参数量（单位：百万）。

        返回:
            dict: {"total_M": float, "trainable_M": float}
        """
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_M": round(total / 1e6, 3),
                "trainable_M": round(trainable / 1e6, 3)}

    def save_pretrained(self, save_dir: str):
        """
        保存模型权重和配置到目录。

        目录结构：
            save_dir/
              model.pt      ← state_dict（PyTorch 格式）
              config.json   ← LLMConfig 序列化

        参数:
            save_dir: 保存目录（自动创建）
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(save_dir) / "model.pt")
        self.config.save(str(Path(save_dir) / "config.json"))
        logger.info(f"模型已保存: {save_dir} "
                    f"({self.count_params()['total_M']:.2f}M 参数)")

    @classmethod
    def from_pretrained(cls, save_dir: str, map_location: str = "cpu") -> "LLM":
        """
        从保存目录加载模型。

        参数:
            save_dir:     保存目录路径（需包含 model.pt 和 config.json）
            map_location: 加载目标设备（"cpu"/"cuda"/"mps"）

        返回:
            LLM: 加载好权重的模型实例
        """
        config = LLMConfig.load(str(Path(save_dir) / "config.json"))
        model  = cls(config)  # 用加载的配置重建模型架构
        state  = torch.load(
            Path(save_dir) / "model.pt",
            map_location=map_location,
            weights_only=True,  # 安全加载，避免 pickle 风险
        )
        model.load_state_dict(state)
        logger.info(f"模型已加载: {save_dir}")
        return model


# ─────────────────────────────────────────────
# 采样辅助函数
# ─────────────────────────────────────────────

def _apply_rep_penalty(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """
    重复惩罚：对已出现的 token 施加惩罚，降低重复生成的概率。

    策略：
      - logit > 0：除以 penalty（降低正 logit）
      - logit < 0：乘以 penalty（使负 logit 更负）

    参数:
        logits:    [B, V] 当前步的 logit
        input_ids: [B, T_hist] 已生成的序列（用于统计哪些 token 已出现）
        penalty:   惩罚系数（> 1 才有惩罚效果，推荐 1.1~1.3）
    """
    for b in range(logits.size(0)):
        # 只对该 batch 中已出现过的唯一 token 施加惩罚
        for tid in input_ids[b].unique():
            if logits[b, tid] < 0:
                logits[b, tid] *= penalty   # 负 logit 更负（更不可能被选）
            else:
                logits[b, tid] /= penalty   # 正 logit 降低
    return logits


def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Top-k 过滤：只保留概率最高的 k 个 token，其余设为 -inf。

    参数:
        logits: [B, V] logit 向量
        k:      保留的 top token 数

    返回:
        过滤后的 logits（非 top-k 位置为 -inf）
    """
    # topk 找出每个 batch 的第 k 大值
    v, _ = torch.topk(logits, k)
    # 将所有小于第 k 大值的 logit 设为 -inf（屏蔽它们）
    logits[logits < v[:, [-1]]] = float("-inf")
    return logits


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Top-p（Nucleus Sampling）过滤：保留累积概率 <= p 的最小词集合。

    算法：
      1. 按概率从大到小排序
      2. 计算累积概率
      3. 将累积概率 > p 的词屏蔽（设为 -inf）
      4. 将屏蔽恢复到原始顺序

    参数:
        logits: [B, V] logit 向量
        p:      核采样截断阈值（0~1，推荐 0.9）
    """
    # 按降序排列
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    # 计算排序后的累积概率
    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    # 找到"累积概率 - 当前词概率 > p"的位置（这些词超出了核范围）
    # 减去当前词概率是为了至少保留一个 token（防止 p 很小时全部被屏蔽）
    remove = cumprobs - F.softmax(sorted_logits, dim=-1) > p
    sorted_logits[remove] = float("-inf")
    # scatter 回原始顺序
    return logits.scatter(1, sorted_idx, sorted_logits)


# ─────────────────────────────────────────────
# Smoke Test
# ─────────────────────────────────────────────

def _smoke_test():
    """
    验证 LLM 完整流程：
      1. 训练前向（loss 计算）
      2. 文本生成（带 KV Cache）
      3. 保存/加载（权重一致性）
    """
    from .model_config import LLMConfig
    import tempfile

    # 使用 tiny 配置（快速验证）
    cfg = LLMConfig(
        vocab_size=256, hidden_size=64, num_layers=2,
        num_heads=4, num_kv_heads=2, max_seq_len=32,
    )
    model = LLM(cfg)
    params = model.count_params()
    logger.info(f"Tiny LLM 参数量: {params}")

    # 训练前向
    ids    = torch.randint(0, 256, (2, 16))  # [B=2, T=16]
    labels = ids.clone()
    out    = model(ids, labels=labels)
    assert out["loss"] is not None
    logger.info(f"训练 loss: {out['loss'].item():.4f}")

    # 推理生成
    gen = model.generate(ids[:1, :4], max_new_tokens=8, eos_token_id=1)
    assert gen.shape[0] == 1
    assert gen.shape[1] > 4  # 至少生成了一些新 token
    logger.info(f"生成序列形状: {gen.shape}")

    # 保存 / 加载
    with tempfile.TemporaryDirectory() as tmpdir:
        model.save_pretrained(tmpdir)
        loaded = LLM.from_pretrained(tmpdir)
        # 验证权重一致性
        for (k1, v1), (k2, v2) in zip(
            model.state_dict().items(), loaded.state_dict().items()
        ):
            assert torch.allclose(v1, v2), f"权重不一致: {k1}"
        logger.info("权重保存/加载一致性验证通过 ✓")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _smoke_test()
