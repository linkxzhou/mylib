"""
llm_from0/vision_encoder.py
视觉编码器封装（CLIP / SigLIP）和视觉 Projector。

## 视觉编码器的作用
  将原始图像（3×H×W 的 RGB 像素矩阵）转换为语义 patch embedding 序列，
  供后续 Projector 对齐到 LLM 的语义空间。

## 技术路线
  本项目使用 CLIP ViT-B/32（默认）或 SigLIP：
    输入：[B, 3, 224, 224]（经 CLIPImageProcessor 归一化）
    输出：[B, N_patches, D_vision]
    其中 N_patches = (224/32)^2 = 49，D_vision = 768

  为什么用 CLIP/SigLIP？
    - 已在大规模图文对上预训练，视觉特征有丰富语义
    - 开源且 HuggingFace 可直接加载
    - 冻结后作为特征提取器，不需要额外训练

## VisionProjector 的作用
  CLIP 输出维度（D_vision=768）与 LLM 的隐藏维度（H_llm，如 256/512）不同，
  需要一个投影层将 [B, N_vis, D_vision] → [B, N_img, H_llm]：
    1. 维度对齐：将视觉特征映射到 LLM 可理解的空间
    2. Token 压缩（可选）：将 49 个 patch token 池化为更少的 token（如 16/64），
       减少 LLM 的序列长度，降低计算量

## 支持的 Projector 类型
  - linear:    单层线性变换（最简单，参数少）
  - ln_linear: LayerNorm + Linear（稳定性更好）
  - mlp:       两层 MLP + GELU（表达力最强，LLaVA 同款）
"""
import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger("llm_from0")


class VisionEncoder(nn.Module):
    """
    冻结的视觉编码器包装器，统一输出 image_embeds: [B, N_patches, D_vision]。

    支持：
      - CLIP ViT-B/32：openai/clip-vit-base-patch32
      - CLIP ViT-L/14：openai/clip-vit-large-patch14
      - SigLIP：google/siglip-base-patch16-224（类 CLIP，但使用 sigmoid loss）

    ## CLIP 输出处理
      CLIPVisionModel 的 last_hidden_state 形状为 [B, N+1, D]，
      其中第 0 个位置是 CLS token（全局特征），第 1~N 是 patch token。
      VLM 通常只使用 patch token（去掉 CLS），得到 [B, N, D]。

    参数:
        model_name_or_path: HuggingFace 模型名或本地路径
        freeze:             是否冻结所有参数（推荐 True）
    """

    def __init__(
        self,
        model_name_or_path: str  = "openai/clip-vit-base-patch32",
        freeze:             bool = True,
    ):
        super().__init__()
        self.model_name  = model_name_or_path
        self.hidden_size: int = 0   # 视觉特征维度（加载后设置）
        self.num_patches: int = 0   # patch token 数量（加载后设置）
        self._model      = None     # 视觉编码器模型
        self._processor  = None     # 图像预处理器
        self._load(model_name_or_path, freeze)

    def _load(self, name: str, freeze: bool):
        """
        加载视觉编码器模型和预处理器。

        优先尝试 CLIP 专用接口，失败则回退到 AutoModel。
        """
        try:
            from transformers import CLIPVisionModel, CLIPImageProcessor
            from transformers import AutoModel, AutoProcessor
        except ImportError:
            raise ImportError(
                "请安装 transformers: pip install transformers\n"
                "也需要: pip install Pillow"
            )

        logger.info(f"加载视觉编码器: {name}...")
        try:
            # 优先用 CLIP 专用接口（更精确的 config 访问）
            self._model     = CLIPVisionModel.from_pretrained(name)
            self._processor = CLIPImageProcessor.from_pretrained(name)
            cfg = self._model.config
            self.hidden_size = cfg.hidden_size      # ViT-B: 768, ViT-L: 1024
            ps               = cfg.patch_size       # patch 大小（ViT-B/32: 32）
            img_s            = cfg.image_size       # 输入图像尺寸（通常 224）
            # patch token 数 = (image_size / patch_size)^2
            self.num_patches = (img_s // ps) ** 2  # 224/32 → 7×7 = 49
        except Exception as e:
            logger.warning(f"CLIP 接口加载失败，回退到 AutoModel: {e}")
            # 回退：通用接口（兼容 SigLIP 等）
            self._model     = AutoModel.from_pretrained(name)
            self._processor = AutoProcessor.from_pretrained(name)
            self.hidden_size = self._model.config.hidden_size
            self.num_patches = 49  # 默认（224/32)^2

        # 冻结所有参数（CLIP 已充分预训练，不需要微调）
        if freeze:
            for p in self._model.parameters():
                p.requires_grad_(False)
            n_params = sum(p.numel() for p in self._model.parameters())
            logger.info(
                f"视觉编码器已冻结，参数量: {n_params/1e6:.1f}M，"
                f"hidden_size={self.hidden_size}，"
                f"num_patches={self.num_patches}"
            )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        将图像张量编码为 patch embeddings。

        参数:
            pixel_values: [B, 3, H, W]（由 preprocess() / CLIPImageProcessor 输出）

        返回:
            [B, num_patches, hidden_size] patch embedding 序列
            注意：已去除 CLS token（index 0）
        """
        out = self._model(pixel_values=pixel_values)
        # CLIPVisionModel.last_hidden_state: [B, 1+N, D]
        # index 0 是 CLS token（全局表示），1: 是 patch token
        embeds = out.last_hidden_state[:, 1:, :]  # [B, N, D]（去掉 CLS）
        return embeds

    def get_hidden_size(self) -> int:
        """返回视觉特征维度"""
        return self.hidden_size

    def get_num_patches(self) -> int:
        """返回 patch token 数量（不含 CLS）"""
        return self.num_patches

    def preprocess(self, images, return_tensors: str = "pt") -> torch.Tensor:
        """
        使用 CLIPImageProcessor 预处理图像。

        预处理包括：resize → center_crop → normalize（均值/标准差归一化）

        参数:
            images:         PIL.Image 或 PIL.Image 列表
            return_tensors: 返回格式（"pt" = PyTorch Tensor）

        返回:
            pixel_values: [B, 3, H, W] float tensor
        """
        out = self._processor(images=images, return_tensors=return_tensors)
        return out["pixel_values"]


# ─────────────────────────────────────────────
# Vision Projector（维度对齐 + 可选 Token 压缩）
# ─────────────────────────────────────────────

class VisionProjector(nn.Module):
    """
    视觉 Projector：将视觉特征 [B, N_vis, D_vision] 对齐到 LLM 空间 [B, N_img, H_llm]。

    两个功能：
      1. Token 池化（当 num_image_tokens < num_vis_tokens 时）：
         将 N_vis 个 patch token 压缩为 N_img 个 token（减少 LLM 序列长度）
         实现：线性变换 [B, D, N_vis] → [B, D, N_img]

      2. 维度投影：将 D_vision 映射到 H_llm
         实现：linear / ln_linear / mlp（见下文）

    ## Projector 类型比较
      linear:    Linear(D_v → H_l)
                 优：参数最少（D_v×H_l）；缺：表达力弱
      ln_linear: LayerNorm(D_v) → Linear(D_v → H_l)
                 优：LayerNorm 归一化后稳定训练；参数量同 linear
      mlp:       Linear(D_v → mid) → GELU → Linear(mid → H_l)
                 优：非线性，表达力最强，实践效果通常最好；
                 缺：参数量约 2×linear

    参数:
        vision_hidden:    视觉编码器输出维度 D_vision（CLIP ViT-B: 768）
        llm_hidden:       LLM 隐藏层维度 H_llm
        projector_type:   投影类型："linear" / "ln_linear" / "mlp"
        num_image_tokens: 目标 token 数 N_img（LLM 侧，经过池化压缩）
        num_vis_tokens:   视觉编码器输出 patch 数 N_vis（= num_patches）
        dropout:          MLP 内 Dropout 概率（仅 mlp 类型有效）
    """

    def __init__(
        self,
        vision_hidden:    int,
        llm_hidden:       int,
        projector_type:   str   = "mlp",   # linear | ln_linear | mlp
        num_image_tokens: int   = 64,      # 目标 token 数（LLM 侧）
        num_vis_tokens:   int   = 49,      # CLIP 输出的 patch 数
        dropout:          float = 0.0,
    ):
        super().__init__()
        self.num_image_tokens = num_image_tokens
        self.num_vis_tokens   = num_vis_tokens
        self.projector_type   = projector_type

        # ── Token 池化（当目标 token 数 < 原始 patch 数时）────────
        self.need_pool = (num_image_tokens < num_vis_tokens)
        if self.need_pool:
            # 线性池化：将 N_vis 个 token 压缩为 N_img 个
            # 通过转置后在 N 维度做线性变换
            # [B, D_v, N_vis] × [N_vis, N_img] → [B, D_v, N_img]
            self.pool = nn.Linear(num_vis_tokens, num_image_tokens, bias=False)

        # ── 维度投影（三种结构）────────────────────────────────
        if projector_type == "linear":
            # 最简单：直接线性投影
            self.proj = nn.Linear(vision_hidden, llm_hidden, bias=False)

        elif projector_type == "ln_linear":
            # LayerNorm 后线性投影（训练更稳定）
            self.proj = nn.Sequential(
                nn.LayerNorm(vision_hidden),                       # 归一化视觉特征
                nn.Linear(vision_hidden, llm_hidden, bias=False),  # 线性投影
            )

        elif projector_type == "mlp":
            # 两层 MLP（推荐，LLaVA 使用类似结构）
            mid = (vision_hidden + llm_hidden) // 2  # 中间维度（两者均值）
            self.proj = nn.Sequential(
                nn.Linear(vision_hidden, mid, bias=False),  # 第一层：D_v → mid
                nn.GELU(),                                   # 非线性激活
                nn.Dropout(dropout),                         # 可选 Dropout
                nn.Linear(mid, llm_hidden, bias=False),      # 第二层：mid → H_l
            )
        else:
            raise ValueError(
                f"未知 projector_type: '{projector_type}'，"
                f"支持: linear / ln_linear / mlp"
            )

        # ── 权重初始化（Xavier 均匀分布）─────────────────────────
        self._init()

    def _init(self):
        """Xavier 初始化所有线性层（比默认的随机初始化更稳定）"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, image_embeds: torch.Tensor) -> torch.Tensor:
        """
        将视觉特征投影到 LLM 隐藏空间。

        参数:
            image_embeds: [B, N_vis, D_vision]，视觉编码器的 patch embeddings

        返回:
            [B, N_img, H_llm]，对齐后的视觉 token embeddings
        """
        if self.need_pool:
            # Token 池化：
            # [B, N_vis, D_v] → transpose → [B, D_v, N_vis]
            x = image_embeds.permute(0, 2, 1)  # [B, D_v, N_vis]
            # Linear 池化：[B, D_v, N_vis] × W[N_vis, N_img] → [B, D_v, N_img]
            x = self.pool(x)                    # [B, D_v, N_img]
            # 转回：[B, N_img, D_v]
            x = x.permute(0, 2, 1)
        else:
            x = image_embeds  # [B, N_vis, D_v]（不需要池化）

        # 维度投影：[B, N_img, D_v] → [B, N_img, H_llm]
        return self.proj(x)
