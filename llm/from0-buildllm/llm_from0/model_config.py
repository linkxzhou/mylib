"""
llm_from0/model_config.py
LLMConfig / VLMConfig 扩展版：校验、参数量精确估算、JSON 序列化/反序列化。

与 config.py 中的简版 LLMConfig 相比，本模块版本更完整：
  - SwiGLU intermediate_size 按 8/3 × H 并向 128 对齐
  - 提供精确的参数量估算（区分 Q/K/V/O 投影）
  - 支持 save/load 到 JSON 文件，方便 checkpoint 复现
"""
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("llm_from0")


# ─────────────────────────────────────────────
# LLMConfig（完整版）
# ─────────────────────────────────────────────

@dataclass
class LLMConfig:
    """
    LLM 超参数完整配置（训练/推理共用）。

    核心设计原则：
      - 所有超参数均有合理默认值，可单独修改
      - __post_init__ 自动计算派生字段（intermediate_size）
      - _validate() 在初始化时自动校验参数合法性

    参数说明：
      vocab_size:       词表大小（必须 >= 256）
      hidden_size:      隐藏层维度 H，通常是 num_heads 的倍数
      num_layers:       Transformer 解码器层数 L
      num_heads:        Multi-head Attention 的 Query head 数 Nh
      num_kv_heads:     GQA 的 KV head 数（Nkv <= Nh，Nkv | Nh）
                        Nkv == Nh 即标准 MHA；Nkv == 1 即 MQA
      intermediate_size: FFN 中间维度 I（0 = 自动按 SwiGLU 公式计算）
      max_seq_len:      最大序列长度，影响 RoPE 频率和 KV cache 大小
      use_moe:          是否用混合专家层替换普通 FFN
      rope_theta:       RoPE 基础频率（Llama2: 10000, Llama3: 500000）
      rope_scaling:     NTK-aware scaling 倍率（None=关闭，推荐 4.0 做上下文扩展）
      tie_word_embeddings: 是否共享 embedding 和 lm_head 的权重（节省 V×H 参数）
    """
    profile:           str   = "tiny"       # 配置档位标识（仅用于命名和日志）
    vocab_size:        int   = 4096         # 词汇表大小
    hidden_size:       int   = 128          # 隐藏层维度 H
    num_layers:        int   = 2            # Transformer 层数
    num_heads:         int   = 4            # Q head 数 Nh
    num_kv_heads:      int   = 4            # KV head 数（GQA: Nkv <= Nh）
    intermediate_size: int   = 0            # FFN 中间维度，0=自动计算（8/3 × H，向 128 对齐）
    max_seq_len:       int   = 256          # 最大序列长度

    # ── 正则化 ─────────────────────────────────
    dropout:           float = 0.0          # Dropout 概率（预训练建议 0.0，SFT 可设 0.05）
    norm_eps:          float = 1e-5         # RMSNorm epsilon，防止除零

    # ── 权重共享 ───────────────────────────────
    tie_word_embeddings: bool = True        # True: lm_head.weight = embed_tokens.weight

    # ── MoE（混合专家）─────────────────────────
    use_moe:           bool  = False        # 是否启用 MoE FFN
    num_experts:       int   = 4            # 总专家数
    top_k_experts:     int   = 2            # 每个 token 激活的专家数（稀疏 MoE）

    # ── RoPE 位置编码 ──────────────────────────
    rope_theta:        float = 10000.0      # RoPE 基础旋转频率 θ
    rope_scaling:      Optional[float] = None  # NTK 长上下文外推倍率（None=不启用）

    # ── 精度与架构元信息 ───────────────────────
    dtype:             str   = "float32"    # 训练精度（在 trainer 中覆盖为 autocast dtype）
    model_type:        str   = "llm_from0"  # HuggingFace config.json 的 model_type 字段

    def __post_init__(self):
        """
        初始化后自动处理：
          1. 若 intermediate_size == 0，按 SwiGLU 公式自动计算
          2. 调用 _validate() 检查参数合法性
        """
        if self.intermediate_size == 0:
            # SwiGLU 论文推荐 I = 8/3 × H，向 128 对齐以提高矩阵乘法效率
            raw = int(self.hidden_size * 8 / 3)
            self.intermediate_size = ((raw + 127) // 128) * 128
        self._validate()

    def _validate(self):
        """
        参数合法性校验，不满足时直接抛出 AssertionError，快速发现配置错误。
        """
        # hidden_size 必须能被 num_heads 整除（每个 head 的维度 = H / Nh）
        assert self.hidden_size % self.num_heads == 0, \
            f"hidden_size({self.hidden_size}) % num_heads({self.num_heads}) != 0"
        # num_heads 必须能被 num_kv_heads 整除（GQA 分组约束）
        assert self.num_heads % self.num_kv_heads == 0, \
            f"num_heads({self.num_heads}) % num_kv_heads({self.num_kv_heads}) != 0"
        assert self.num_layers >= 1, "num_layers 至少为 1"
        assert self.vocab_size >= 256, "vocab_size 过小，建议 >= 4096"

    def estimate_params(self) -> dict:
        """
        精确估算模型各组件参数量（单位：百万，保留2位小数）。

        计算公式（不含 bias）：
          Embedding:  V × H
          Q_proj:     L × H × H         （每层）
          K_proj:     L × H × (Nkv × head_dim)  （GQA 节省 KV 投影）
          V_proj:     L × H × (Nkv × head_dim)
          O_proj:     L × H × H
          FFN(SwiGLU):L × (H×I + H×I + I×H)    （gate + up + down）
          Norm:       L × 2 × H + H    （每层 pre_attn_norm + pre_ffn_norm，最终 norm）
          LM Head:    V × H（若不 tie_word_embeddings）

        返回:
            dict: 各组件参数量（百万）及总量 total_M
        """
        V   = self.vocab_size
        H   = self.hidden_size
        L   = self.num_layers
        Nh  = self.num_heads
        Nkv = self.num_kv_heads
        I   = self.intermediate_size
        head_dim = H // Nh  # 每个 head 的维度

        # 词嵌入层（embedding table）
        emb    = V * H
        # 注意力投影（Q/K/V/O）
        q_proj = L * H * H
        k_proj = L * H * (Nkv * head_dim)  # GQA: KV head 数更少
        v_proj = L * H * (Nkv * head_dim)
        o_proj = L * H * H
        # SwiGLU FFN：gate proj + up proj + down proj
        # W_gate: H→I, W_up: H→I, W_down: I→H
        mlp    = L * (H * I * 2 + I * H)
        # RMSNorm 参数：每层 2 个（pre_attn + pre_ffn）+ 最终 1 个
        norm   = L * 2 * H + H
        # lm_head（tie=True 则与 embedding 共享，不额外计算）
        lm_hd  = 0 if self.tie_word_embeddings else V * H

        total = emb + q_proj + k_proj + v_proj + o_proj + mlp + norm + lm_hd
        return {
            "embedding_M":  round(emb / 1e6, 2),
            "attention_M":  round((q_proj + k_proj + v_proj + o_proj) / 1e6, 2),
            "mlp_M":        round(mlp / 1e6, 2),
            "norm_M":       round(norm / 1e6, 2),
            "lm_head_M":    round(lm_hd / 1e6, 2),
            "total_M":      round(total / 1e6, 2),
        }

    def to_dict(self) -> dict:
        """序列化为字典（使用 dataclasses.asdict，自动处理嵌套对象）"""
        return asdict(self)

    def save(self, path: str):
        """
        保存配置为 JSON 文件，自动创建父目录。
        通常保存在 checkpoints/{name}/config.json。
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"LLMConfig 保存: {path}")

    @classmethod
    def from_dict(cls, d: dict) -> "LLMConfig":
        """
        从字典创建 LLMConfig，自动忽略未知字段（向前兼容旧版本配置文件）。
        """
        # 只取 dataclass 已声明的字段，多余字段忽略
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def load(cls, path: str) -> "LLMConfig":
        """从 JSON 文件加载配置"""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ─────────────────────────────────────────────
# VLMConfig（完整版）
# ─────────────────────────────────────────────

@dataclass
class VLMConfig:
    """
    VLM（视觉语言模型）配置。

    VLM 结构 = Vision Encoder + Projector + LLM：
      1. Vision Encoder（默认 CLIP ViT-B/32）将图像转换为 patch embeddings
         输出形状: [B, num_raw_tokens, vision_hidden]
      2. Projector 将视觉特征映射到 LLM 的隐藏空间
         输出形状: [B, num_image_tokens, llm_hidden_size]
         支持可选的 token pooling（压缩 patch 数）
      3. LLM 将视觉 token 与文本 token 拼接后处理

    冻结策略（freeze_llm）：
        0 = 全参数训练（Stage 2 精调）
        1 = 仅冻结大部分，开放首尾层（渐进解冻）
        2 = 完全冻结 LLM（Stage 1 对齐训练）
    """
    # ── 模型元信息 ─────────────────────────────
    model_type:      str   = "vlm_from0"   # 模型类型标识

    # ── 视觉编码器 ─────────────────────────────
    vision_encoder:  str   = "openai/clip-vit-base-patch32"  # HuggingFace 模型名
    image_size:      int   = 224           # 输入图像尺寸（正方形，224×224）
    patch_size:      int   = 32            # patch 大小（CLIP ViT-B/32 的 patch = 32）
    vision_hidden:   int   = 768           # vision encoder 输出维度（ViT-B: 768）
    # raw patch 数 = (image_size / patch_size)^2，例如 (224/32)^2 = 49
    num_raw_tokens:  int   = 49            # vision encoder 输出的 patch token 数

    # ── Projector 配置 ─────────────────────────
    projector_type:  str   = "mlp"         # 投影层结构: linear | ln_linear | mlp
    # 经过 projector 后传给 LLM 的视觉 token 数（可通过 pooling 压缩）
    num_image_tokens: int  = 64            # LLM 侧视觉 token 数（< num_raw_tokens 时启用 pooling）

    # ── 特殊 token ─────────────────────────────
    image_token_id:  int   = -1            # <image> token 的 id，-1 表示未初始化（由 tokenizer 决定）

    # ── 冻结策略 ───────────────────────────────
    freeze_vision:   bool  = True          # 是否冻结视觉编码器（推荐 True，CLIP 已充分预训练）
    freeze_llm:      int   = 2             # LLM 冻结级别: 0=不冻 1=冻大部分 2=全冻
    train_projector: bool  = True          # 是否训练 projector（Stage 1 必须为 True）

    # ── LoRA 微调可选项 ─────────────────────────
    train_lora:      bool  = False         # Stage 2 可用 LoRA 在 LLM 上轻量微调
    lora_r:          int   = 8             # LoRA 秩 r
    lora_alpha:      int   = 16            # LoRA scaling 因子 alpha

    def estimate_trainable(self, llm_params_m: float) -> dict:
        """
        估算可训练参数量（百万），用于训练前确认参数规模。

        参数:
            llm_params_m: LLM 总参数量（百万），由 LLMConfig.estimate_params()['total_M'] 提供
        """
        # Projector 参数量粗估
        proj_m = 0.0
        if self.projector_type == "linear":
            # linear projector: vision_hidden × llm_hidden（简化估算）
            proj_m = self.vision_hidden * llm_params_m / 1e6
        elif self.projector_type in ("ln_linear", "mlp"):
            # MLP projector 通常 < 2M 参数
            proj_m = 2.0
        # 可训练参数 = projector（若训练） + LLM（若不冻结）
        trainable = proj_m if self.freeze_llm == 2 else (proj_m + llm_params_m)
        return {"projector_M": round(proj_m, 3), "trainable_M": round(trainable, 2)}

    def to_dict(self) -> dict:
        """序列化为字典"""
        return asdict(self)

    def save(self, path: str):
        """保存配置为 JSON 文件"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"VLMConfig 保存: {path}")

    @classmethod
    def from_dict(cls, d: dict) -> "VLMConfig":
        """从字典创建 VLMConfig，忽略未知字段"""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def load(cls, path: str) -> "VLMConfig":
        """从 JSON 文件加载配置"""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ─────────────────────────────────────────────
# 预设档位配置
# ─────────────────────────────────────────────

# 三个标准档位预设，由 get_llm_config(profile) 获取
# 注意：这些对象在程序运行期间是共享的，
# get_llm_config 会通过 asdict+重建 返回独立拷贝，避免副作用
PRESETS: dict = {
    # tiny: 极简配置，用于 CI 验证和本地 smoke test，秒级完成
    "tiny": LLMConfig(
        profile="tiny",
        vocab_size=4096,   # 词表小，方便快速 tokenize
        hidden_size=128,   # 极小隐层，推理极快
        num_layers=2,      # 只有 2 层
        num_heads=4,       # 4 个 Q head
        num_kv_heads=4,    # GQA = MHA（kv=q head 数）
        max_seq_len=256,   # 短序列
        dropout=0.0,
    ),

    # small-60m: ~60M 参数，适合在 A100 / 3090 / M2 Pro 上小规模训练
    "small-60m": LLMConfig(
        profile="small-60m",
        vocab_size=32000,  # 中文+英文词表
        hidden_size=512,   # 标准 512 隐层
        num_layers=8,      # 8 层
        num_heads=8,       # 8 Q heads
        num_kv_heads=4,    # GQA: 4 KV groups（节省一半 KV 计算）
        max_seq_len=1024,  # 1K 上下文
        dropout=0.05,      # 小幅 dropout 防过拟合
    ),

    # small-100m: ~100M 参数，本项目目标规模（12层/768dim/GQA）
    "small-100m": LLMConfig(
        profile="small-100m",
        vocab_size=32000,  # 同上
        hidden_size=768,   # ViT-Base 级别隐层维度
        num_layers=12,     # 12 层（对标 BERT-base 结构）
        num_heads=12,      # 12 Q heads（每 head 64 维）
        num_kv_heads=4,    # GQA: 4 KV groups
        max_seq_len=2048,  # 2K 上下文
        dropout=0.05,
    ),
}


def get_llm_config(profile: str = "tiny", **overrides) -> LLMConfig:
    """
    获取指定档位的 LLMConfig 独立拷贝，并可选地覆盖个别字段。

    设计要点：
      - 使用 asdict + 重建，确保返回的是独立对象，不影响 PRESETS
      - overrides 中的值会自动转型到与原字段相同的类型（防止 argparse str 污染 int 字段）

    参数:
        profile:   配置档位名称，可选 "tiny" / "small-60m" / "small-100m"
        **overrides: 要覆盖的字段，如 max_seq_len=512、dropout=0.1

    返回:
        LLMConfig: 新的独立配置实例

    示例:
        # smoke test 用 tiny 但增大 seq_len
        cfg = get_llm_config("tiny", max_seq_len=512)

        # 正式训练用 small-100m，关闭 dropout
        cfg = get_llm_config("small-100m", dropout=0.0)
    """
    if profile not in PRESETS:
        raise ValueError(f"未知 profile '{profile}'，可选: {list(PRESETS)}")
    # asdict 深拷贝，避免修改全局 PRESETS
    d = asdict(PRESETS[profile])
    for k, v in overrides.items():
        if k in d:
            # 自动类型转换（保持与原字段类型一致）
            original_type = type(d[k])
            d[k] = original_type(v)
        else:
            logger.warning(f"get_llm_config: 未知字段 '{k}'，已忽略")
    return LLMConfig(**d)
