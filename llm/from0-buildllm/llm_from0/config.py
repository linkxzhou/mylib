"""
llm_from0/config.py
全局配置：路径、日志、设备检测、三档 LLM/VLM 默认配置。

本模块是整个项目的"配置中枢"，负责：
1. 统一日志格式（同时输出到控制台和可选的文件）
2. 自动检测可用设备（CUDA / Apple MPS / CPU）并推荐训练参数
3. 定义所有目录路径，自动创建不存在的目录
4. 提供 LLMConfig / VLMConfig 两套配置 dataclass
5. 预设 tiny / small-60m / small-100m 三档配置，支持命令行覆盖
"""
import json
import logging
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch

# ─────────────────────────────────────────────
# 日志
# ─────────────────────────────────────────────

def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    初始化并返回项目级 Logger。

    参数:
        level:    日志级别，默认 "INFO"
        log_file: 若指定，则同时将日志写入文件（自动创建父目录）

    返回:
        logging.Logger: 名为 "llm_from0" 的 Logger 实例
    """
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    # 默认输出到标准输出（控制台）
    handlers = [logging.StreamHandler()]
    if log_file:
        # 若指定了日志文件，自动创建目录并追加 FileHandler
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format=fmt, handlers=handlers, force=True)
    return logging.getLogger("llm_from0")

# 模块加载时即创建一个全局 Logger，所有子模块通过 logging.getLogger("llm_from0") 共享
logger = setup_logging()

# ─────────────────────────────────────────────
# 设备检测
# ─────────────────────────────────────────────

def detect_device():
    """
    自动检测最优计算设备，并返回建议的训练配置。

    检测优先级：CUDA > Apple MPS > CPU

    返回:
        tuple: (device_str, dtype_str, recommended_batch_size, num_workers)
            - device_str:            "cuda" / "mps" / "cpu"
            - dtype_str:             "bfloat16" / "float32"（MPS/CPU 用 float32）
            - recommended_batch_size: 根据显存/内存估算的推荐批大小
            - num_workers:           DataLoader 建议 worker 数（MPS/CPU 用 0）
    """
    if torch.cuda.is_available():
        # ── CUDA 设备 ──────────────────────────────
        n = torch.cuda.device_count()
        mem = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
        # 批大小根据显存线性估算，最小4最大64
        bs = min(64, max(4, mem // 2))
        logger.info(f"CUDA 可用: {n} 块 GPU, 显存约 {mem}GB, 推荐 batch_size={bs}")
        # CUDA 支持 bfloat16 混合精度，最多使用 8 个 worker
        return "cuda", "bfloat16", bs, min(8, os.cpu_count() or 4)

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        # ── Apple Silicon MPS ──────────────────────
        if torch.backends.mps.is_available():
            # 获取系统总内存（优先 psutil，回退 sysctl）
            try:
                import psutil
                mem = psutil.virtual_memory().total // (1024 ** 3)
            except ImportError:
                import subprocess
                out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
                mem = int(out.strip()) // (1024 ** 3)
            # MPS 共享内存，批大小更保守
            bs = min(32, max(2, mem // 4))
            logger.info(f"Apple MPS 可用, 内存约 {mem}GB, 推荐 batch_size={bs}")
            # MPS 不支持 bfloat16，num_workers 必须为 0（多进程会引发 fork 问题）
            return "mps", "float32", bs, 0

    # ── CPU 回退 ───────────────────────────────
    logger.info("使用 CPU 训练，推荐 tiny 配置")
    return "cpu", "float32", 2, 0


# ─────────────────────────────────────────────
# 目录配置
# ─────────────────────────────────────────────

@dataclass
class Paths:
    """
    项目目录结构配置。

    所有路径默认为相对路径，调用 resolve() 后转为绝对路径并自动创建目录。
    """
    base_dir:        str = "."               # 项目根目录
    datasets_dir:    str = "datasets"        # 原始数据集目录
    outputs_dir:     str = "outputs"         # 训练输出（日志、评估结果等）
    checkpoints_dir: str = "checkpoints"     # 模型 checkpoint 保存目录
    logs_dir:        str = "logs"            # 训练日志目录
    models_dir:      str = "models"          # 最终模型保存目录
    tokenizer_dir:   str = "models/tokenizer"  # tokenizer 保存目录

    def resolve(self) -> "Paths":
        """
        将所有相对路径解析为绝对路径，并自动创建目录。
        返回 self 以支持链式调用：paths = Paths().resolve()
        """
        base = Path(self.base_dir).resolve()
        for f in ("datasets_dir", "outputs_dir", "checkpoints_dir",
                  "logs_dir", "models_dir", "tokenizer_dir"):
            p = base / getattr(self, f)
            p.mkdir(parents=True, exist_ok=True)  # 递归创建，已存在不报错
            setattr(self, f, str(p))
        return self

    def to_dict(self):
        """序列化为字典，便于 JSON 序列化"""
        return asdict(self)


# ─────────────────────────────────────────────
# LLM 配置三档
# ─────────────────────────────────────────────

@dataclass
class LLMConfig:
    """
    LLM 模型超参数配置。

    支持的档位（profile）：
        tiny       - 用于本地 smoke test，几乎无 GPU 需求
        small-60m  - ~60M 参数小模型，适合单机训练
        small-100m - ~100M 参数，本项目目标规模
    """
    # ── 基础架构 ───────────────────────────────
    profile:    str = "tiny"               # 配置档位名称，仅作标识用
    vocab_size: int = 4096                 # 词表大小
    hidden_size: int = 128                 # 隐藏层维度 H
    num_layers:  int = 2                   # Transformer 层数 L
    num_heads:   int = 4                   # Query head 数 Nh
    num_kv_heads: int = 4                  # KV head 数 Nkv（GQA: Nkv <= Nh）
    intermediate_size: int = 0             # FFN 中间维度，0 = 自动设置为 4*H
    max_seq_len: int = 256                 # 最大序列长度（训练/推理上限）

    # ── 正则化 ─────────────────────────────────
    dropout:  float = 0.0                  # Dropout 概率（预训练通常设 0）
    norm_eps: float = 1e-5                 # RMSNorm 数值稳定性 epsilon

    # ── 架构开关 ───────────────────────────────
    tie_word_embeddings: bool = True       # 是否共享 embedding 和 lm_head 权重（节省参数）
    use_moe:   bool  = False               # 是否启用 MoE（混合专家）FFN
    num_experts: int = 4                   # MoE 专家数量
    top_k_experts: int = 2                 # 每个 token 激活的专家数

    # ── RoPE 位置编码 ──────────────────────────
    rope_theta:   float = 10000.0          # RoPE 基础频率 θ
    rope_scaling: Optional[float] = None   # NTK-aware scaling 因子（None=不启用）

    # ── 训练精度 ───────────────────────────────
    dtype: str = "float32"                 # 计算精度: float32 | float16 | bfloat16

    def __post_init__(self):
        """初始化后自动计算 intermediate_size（若设为 0）"""
        if self.intermediate_size == 0:
            # SwiGLU 常用 4×H 作为中间维度
            self.intermediate_size = self.hidden_size * 4

    def estimate_params(self) -> dict:
        """
        估算模型参数量（单位：百万）。

        注意：此处使用简化公式，实际参数量可能略有出入（忽略 bias 等细节）。

        返回:
            dict: 各组件参数量及总参数量（_M 后缀表示百万）
        """
        V, H, L = self.vocab_size, self.hidden_size, self.num_layers
        Hkv = self.num_kv_heads
        I   = self.intermediate_size

        # Embedding 层：V × H
        emb = V * H
        # 注意力层：Q/K/V/O 投影（简化）
        attn = L * (H*H + H*(Hkv//self.num_heads*H)*2 + H*H)
        # FFN（SwiGLU）：gate + up + down
        mlp  = L * (H*I + I*H + H*I)
        # Norm 层：每块 2 个 + 最终 1 个
        norm = L * 2 * H + H
        # lm_head（tie=True 则不额外计算）
        lm_head = 0 if self.tie_word_embeddings else V * H

        total = emb + attn + mlp + norm + lm_head
        return {
            "embedding_M": emb/1e6,
            "attention_M": attn/1e6,
            "mlp_M":       mlp/1e6,
            "norm_M":      norm/1e6,
            "lm_head_M":   lm_head/1e6,
            "total_M":     total/1e6,
        }

    def to_dict(self):
        """序列化为字典"""
        return asdict(self)


# ─────────────────────────────────────────────
# VLM 配置
# ─────────────────────────────────────────────

@dataclass
class VLMConfig:
    """
    VLM（视觉语言模型）配置。

    VLM 由三部分组成：
        1. Vision Encoder（CLIP/SigLIP）：将图像编码为 patch embeddings
        2. Projector（MLP）：将视觉特征对齐到 LLM 的隐藏空间
        3. LLM：处理文本（含视觉 token）并生成回答
    """
    # ── 视觉编码器 ─────────────────────────────
    vision_encoder: str  = "openai/clip-vit-base-patch32"  # HuggingFace 模型名或本地路径
    image_size:     int  = 224              # 输入图像分辨率（正方形）
    patch_size:     int  = 32               # Vision patch 大小（CLIP base: 32）
    num_image_tokens: int = 64              # Projector 输出的视觉 token 数（LLM 侧）
    vision_hidden:  int  = 768             # Vision encoder 输出维度

    # ── Projector ─────────────────────────────
    projector_type: str  = "mlp"           # 投影层类型: linear | ln_linear | mlp

    # ── 冻结策略 ───────────────────────────────
    freeze_vision: bool  = True            # 是否冻结 vision encoder（通常为 True）
    freeze_llm:    int   = 2               # LLM 冻结程度: 0=全参 1=冻结大部分 2=全冻
    train_projector: bool = True           # 是否训练 projector（对齐阶段必须为 True）

    # ── LoRA 可选 ─────────────────────────────
    train_lora:    bool  = False           # 是否对 LLM 使用 LoRA 微调
    lora_r:        int   = 8               # LoRA 秩 r

    def to_dict(self):
        """序列化为字典"""
        return asdict(self)


# ─────────────────────────────────────────────
# 预设档位
# ─────────────────────────────────────────────

# 三档预设配置，通过 get_llm_config(profile) 获取
PROFILES: dict = {
    # tiny: 2层/128dim，用于 CI/smoke test，秒级完成
    "tiny": LLMConfig(
        profile="tiny", vocab_size=4096,  hidden_size=128,  num_layers=2,
        num_heads=4,  num_kv_heads=4,  max_seq_len=256,  dropout=0.0),

    # small-60m: ~60M 参数，可在消费级 GPU 上完整训练
    "small-60m": LLMConfig(
        profile="small-60m", vocab_size=32000, hidden_size=512,  num_layers=8,
        num_heads=8,  num_kv_heads=4,  max_seq_len=1024, dropout=0.05),

    # small-100m: ~100M 参数，本项目目标规模，12层/768dim
    "small-100m": LLMConfig(
        profile="small-100m", vocab_size=32000, hidden_size=768,  num_layers=12,
        num_heads=12, num_kv_heads=4,  max_seq_len=2048, dropout=0.05),
}


def get_llm_config(profile: str = "tiny", **overrides) -> LLMConfig:
    """
    获取指定档位的 LLMConfig，并可选地通过关键字参数覆盖个别字段。

    参数:
        profile:   档位名称，可选 "tiny" / "small-60m" / "small-100m"
        **overrides: 要覆盖的字段，例如 get_llm_config("tiny", max_seq_len=512)

    返回:
        LLMConfig 实例（独立拷贝，不影响全局 PROFILES）

    示例:
        cfg = get_llm_config("small-60m", dropout=0.1)
    """
    if profile not in PROFILES:
        raise ValueError(f"未知 profile '{profile}'，可选: {list(PROFILES)}")
    cfg = PROFILES[profile]
    # 通过命令行传入的覆盖参数，自动类型转换（保持与字段原类型一致）
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, type(getattr(cfg, k))(v))
    return cfg


# ─────────────────────────────────────────────
# 全局配置构建函数
# ─────────────────────────────────────────────

def build_config(profile: str = "tiny", base_dir: str = ".") -> dict:
    """
    一键构建完整配置字典（设备 + 路径 + LLM + VLM + 参数估算）。

    通常在脚本入口处调用一次，得到 cfg 后传递给各组件。

    返回:
        dict: 包含 profile / device / dtype / paths / llm / vlm / param_estimate 的完整配置
    """
    device, dtype, bs, nw = detect_device()      # 自动检测设备
    paths = Paths(base_dir=base_dir).resolve()    # 解析并创建所有目录
    llm   = get_llm_config(profile)
    llm.dtype = dtype                             # 用检测到的精度覆盖默认值
    vlm   = VLMConfig()
    return {
        "profile":  profile,
        "device":   device,
        "dtype":    dtype,
        "recommended_batch_size": bs,
        "num_workers": nw,
        "paths":    paths.to_dict(),
        "llm":      llm.to_dict(),
        "vlm":      vlm.to_dict(),
        "param_estimate": llm.estimate_params(),  # 参数量估算（百万）
    }


def save_config_snapshot(cfg: dict, path: str):
    """
    将配置快照以 JSON 格式持久化，方便实验复现。

    参数:
        cfg:  build_config() 返回的配置字典
        path: 保存路径（自动创建父目录）
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    logger.info(f"配置快照已保存: {path}")
