"""
llm_from0/vlm_model.py
VLM（视觉语言模型）主体：LLM + VisionEncoder + VisionProjector → 图文生成。

## VLM 整体架构
  输入：图像 [B, 3, H, W] + 文本 token ids [B, T]
  处理流程：
    1. VisionEncoder（CLIP 冻结）：图像 → [B, N_vis, D_vision]
    2. VisionProjector（可训练）：[B, N_vis, D_v] → [B, N_img, H_llm]
    3. Embedding 插入：将 <image> token 替换为视觉 embedding
    4. LLM 前向：拼接后的 embedding 序列 → logits → loss / 生成

## 训练阶段策略
  Stage 1（对齐预训练）：
    - 冻结：VisionEncoder（完全冻结）+ LLM（完全冻结）
    - 训练：只训练 VisionProjector
    - 目的：让 projector 学会将视觉特征对齐到 LLM 的语义空间
    - 数据：大规模图文对（LAION/CC 等 caption 数据）

  Stage 2（图文指令微调）：
    - 冻结：VisionEncoder
    - 训练：LLM（全部或部分）+ VisionProjector
    - 目的：使模型具备图文问答能力
    - 数据：图文指令数据集（VQA/LLaVA-Instruct 等）

## <image> Token 替换机制
  文本输入中用 <image> 作为图像位置占位符：
    input_ids = [..., <image_token_id>, ..., text_tokens...]
  _build_multimodal_input() 找到 <image> 的位置，
  将该 token 的 embedding 替换为 N_img 个视觉 embedding，
  序列长度从 T 变为 T - 1 + N_img。
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import LLM
from .model_config import LLMConfig, VLMConfig
from .vision_encoder import VisionEncoder, VisionProjector

logger = logging.getLogger("llm_from0")

# <image> token 的字符串形式（tokenizer 中的特殊 token）
IMAGE_TOKEN = "<image>"


class VLM(nn.Module):
    """
    完整视觉语言模型（VLM）。

    组成：
      - self.llm:        LLM 主体（Transformer 解码器）
      - self.vision_enc: VisionEncoder（CLIP，通常冻结）
      - self.projector:  VisionProjector（MLP 投影）

    支持：
      - 训练模式：image + text + labels → loss
      - 推理模式：image + text_prompt → 生成文本
      - 纯文本模式：不传 pixel_values → 仅 LLM 处理文本
    """

    def __init__(
        self,
        llm:            LLM,
        vision_enc:     VisionEncoder,
        projector:      VisionProjector,
        vlm_config:     VLMConfig,
        image_token_id: int,         # <image> token 对应的 id（由 tokenizer 决定）
    ):
        super().__init__()
        self.llm            = llm
        self.vision_enc     = vision_enc
        self.projector      = projector
        self.vlm_cfg        = vlm_config
        self.image_token_id = image_token_id  # 用于在 input_ids 中定位图像位置

        # 根据 VLMConfig 的冻结策略设置各组件的 requires_grad
        self._apply_freeze_strategy()

    def _apply_freeze_strategy(self):
        """
        根据 vlm_cfg 的冻结配置设置各组件的可训练参数。

        冻结配置说明：
          freeze_vision: True = 完全冻结 VisionEncoder（通常始终冻结）
          freeze_llm:
            0 = 全参数训练（Stage 2 完整微调）
            1 = 只训练首层、尾层和最终 norm（渐进解冻）
            2 = 完全冻结 LLM（Stage 1 对齐预训练）
          train_projector: True = 训练 projector
        """
        cfg = self.vlm_cfg

        # ── 视觉编码器 ─────────────────────────
        # 通常保持冻结（CLIP 已充分预训练）
        for p in self.vision_enc.parameters():
            p.requires_grad_(not cfg.freeze_vision)

        # ── LLM ────────────────────────────────
        if cfg.freeze_llm == 2:
            # Stage 1：完全冻结 LLM，只学对齐
            for p in self.llm.parameters():
                p.requires_grad_(False)
        elif cfg.freeze_llm == 1:
            # 渐进解冻：冻结中间层，开放首层+尾层（在较少数据上微调时常用）
            for p in self.llm.parameters():
                p.requires_grad_(False)
            # 首层：第 0 层 TransformerBlock
            for p in self.llm.layers[0].parameters():
                p.requires_grad_(True)
            # 尾层：最后一层 TransformerBlock
            for p in self.llm.layers[-1].parameters():
                p.requires_grad_(True)
            # 最终 norm 层（直接影响 lm_head 输入质量）
            for p in self.llm.norm.parameters():
                p.requires_grad_(True)
        # freeze_llm == 0：不冻结，全参数训练（默认已经是 True）

        # ── Projector ─────────────────────────
        for p in self.projector.parameters():
            p.requires_grad_(cfg.train_projector)

    def count_params(self) -> dict:
        """统计可训练参数量（百万）"""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_M":     round(total     / 1e6, 3),
            "trainable_M": round(trainable / 1e6, 3),
        }

    def _build_multimodal_input(
        self,
        input_ids:    torch.Tensor,              # [B, T] 文本 token ids（含 <image> 占位）
        pixel_values: Optional[torch.Tensor],    # [B, 3, H, W] 图像张量
        labels:       Optional[torch.Tensor],    # [B, T] 标签（训练时使用）
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        将 <image> 占位 token 替换为真实的视觉 embedding。

        处理流程（对每个样本 b）：
          1. token_embeds[b] = embedding(input_ids[b])  [T, H]
          2. 找到 <image> token 的位置 pos
          3. pre  = token_embeds[b, :pos]               [pos, H]
          4. post = token_embeds[b, pos+1:]             [T-pos-1, H]
          5. 拼接：[pre | img_embeds[b] | post]         [pos + N_img + T-pos-1, H]
          6. labels 中的 <image> 位置替换为 -100（图像 token 不计 loss）

        返回:
            (inputs_embeds, new_labels)
            - inputs_embeds: [B, T + N_img - 1, H]（序列变长了）
            - new_labels:    [B, T + N_img - 1] 或 None
        """
        B, T = input_ids.shape
        device = input_ids.device

        # ── 文本词嵌入 ─────────────────────────
        token_embeds = self.llm.embed_tokens(input_ids)  # [B, T, H]

        # 如果没有图像输入，直接返回文本 embedding（纯文本推理）
        if pixel_values is None or self.image_token_id < 0:
            return token_embeds, labels

        # ── 视觉特征 ───────────────────────────
        # 控制是否计算视觉编码器的梯度（冻结时不需要）
        with torch.set_grad_enabled(not self.vlm_cfg.freeze_vision):
            # 视觉编码：[B, 3, H, W] → [B, N_vis, D_v]
            img_embeds = self.vision_enc(pixel_values.to(device))
        # 投影：[B, N_vis, D_v] → [B, N_img, H_llm]
        img_embeds = self.projector(img_embeds)
        N_img = img_embeds.size(1)  # 投影后的视觉 token 数

        # ── 逐样本替换 <image> 位置 ────────────
        new_embeds_list = []
        new_labels_list = [] if labels is not None else None

        for b in range(B):
            ids_b   = input_ids[b]  # [T] 当前样本的 token ids
            # 找到 <image> token 的位置
            img_pos = (ids_b == self.image_token_id).nonzero(as_tuple=True)[0]

            if len(img_pos) == 0:
                # 没有 <image> token（纯文本样本），直接使用文本 embedding
                new_embeds_list.append(token_embeds[b])
                if labels is not None:
                    new_labels_list.append(labels[b])
                continue

            # 只处理第一个 <image> token（简化处理，多图可扩展）
            pos = img_pos[0].item()

            # 拼接：<image> 前的文本 + 视觉 embedding + <image> 后的文本
            pre  = token_embeds[b, :pos]       # [pos, H]
            post = token_embeds[b, pos + 1:]   # [T-pos-1, H]
            new_emb = torch.cat([pre, img_embeds[b], post], dim=0)
            # 新长度 = pos + N_img + (T - pos - 1) = T + N_img - 1
            new_embeds_list.append(new_emb)

            # 同步更新 labels：视觉 token 位置设为 -100（不计 loss）
            if labels is not None:
                lab_b = labels[b]
                img_labels = torch.full((N_img,), -100,
                                        dtype=torch.long, device=device)
                new_lab = torch.cat([lab_b[:pos], img_labels, lab_b[pos + 1:]])
                new_labels_list.append(new_lab)

        # ── 对齐不同长度的序列（pad 到同一长度）──
        max_len = max(e.size(0) for e in new_embeds_list)
        H = new_embeds_list[0].size(-1)
        inputs_embeds = torch.zeros(B, max_len, H,
                                    device=device, dtype=token_embeds.dtype)
        for b, e in enumerate(new_embeds_list):
            inputs_embeds[b, :e.size(0)] = e  # 左对齐填入，右侧为 0

        new_labels = None
        if labels is not None:
            # labels pad -100（pad 位置不计 loss）
            new_labels = torch.full((B, max_len), -100,
                                    dtype=torch.long, device=device)
            for b, l in enumerate(new_labels_list):
                new_labels[b, :l.size(0)] = l

        return inputs_embeds, new_labels

    def forward(
        self,
        input_ids:      torch.Tensor,             # [B, T] 含 <image> 占位的文本 ids
        labels:         Optional[torch.Tensor] = None,    # [B, T] 训练标签
        pixel_values:   Optional[torch.Tensor] = None,    # [B, 3, H, W] 图像张量
        attention_mask: Optional[torch.Tensor] = None,    # 可选注意力掩码
    ) -> Dict:
        """
        VLM 前向传播。

        参数:
            input_ids:      文本 token ids（含 <image> 占位符）
            labels:         训练标签（None = 只做推理）
            pixel_values:   图像张量（None = 纯文本模式）
            attention_mask: 外部注意力掩码（通常为 None，使用自动因果 mask）

        返回:
            dict: {"loss": Tensor 或 None, "logits": [B, T', V]}
        """
        # ── 构建多模态输入 embedding ──────────
        inputs_embeds, new_labels = self._build_multimodal_input(
            input_ids, pixel_values, labels
        )

        # ── LLM 前向（直接使用 inputs_embeds 而非 input_ids）────
        # 绕过 embed_tokens 层，直接输入已处理的 embedding
        B, T, H = inputs_embeds.shape
        x = inputs_embeds

        # 逐层 Transformer 前向
        aux_losses = []
        for layer in self.llm.layers:
            x, aux_loss, _ = layer(x, attention_mask)
            if aux_loss is not None:
                aux_losses.append(aux_loss)  # 收集 MoE aux_loss

        x      = self.llm.norm(x)            # 最终归一化
        logits = self.llm.lm_head(x)         # [B, T', V] logits

        # ── Loss 计算 ─────────────────────────
        loss = None
        if new_labels is not None:
            # shift：logits[t] 预测 new_labels[t+1]
            shift_logits = logits[:, :-1, :].contiguous()      # [B, T'-1, V]
            shift_labels = new_labels[:, 1:].contiguous()       # [B, T'-1]
            loss = F.cross_entropy(
                shift_logits.view(-1, self.llm.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if aux_losses:
                loss = loss + sum(aux_losses) / len(aux_losses)

        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def generate(
        self,
        input_ids:      torch.Tensor,              # [B, T_prompt] 输入 prompt
        pixel_values:   Optional[torch.Tensor] = None,  # [B, 3, H, W]
        max_new_tokens: int   = 128,               # 最多生成 token 数
        temperature:    float = 1.0,               # 采样温度
        top_p:          float = 0.9,               # nucleus 采样
        eos_token_id:   Optional[int] = None,      # 遇到此 token 停止
    ) -> torch.Tensor:
        """
        VLM 自回归生成（简化版，不使用 KV Cache）。

        注意：当前实现每步都重新计算所有历史 token 的中间状态，
        效率较低（适合 smoke test 和小规模推理）。
        生产环境应实现 KV Cache 支持。

        返回:
            [B, T_prompt + T_generated] 完整序列（含 prompt 和生成的文本）
        """
        self.eval()

        # ── 处理 prompt（含图像）─────────────
        inputs_embeds, _ = self._build_multimodal_input(
            input_ids, pixel_values, None
        )
        device = inputs_embeds.device

        # ── 对 prompt 做一次完整前向 ──────────
        x = inputs_embeds
        for layer in self.llm.layers:
            x, _, _ = layer(x)
        x = self.llm.norm(x)
        # 取最后一个位置的 logit 作为第一个生成步的输入
        logits = self.llm.lm_head(x[:, -1, :])  # [B, V]

        generated_ids = input_ids.clone()  # 已生成的完整 ids（从 prompt 开始）

        # ── 逐 token 自回归生成 ───────────────
        for _ in range(max_new_tokens):
            # 采样
            if temperature != 1.0:
                logits = logits / temperature
            if top_p < 1.0:
                from .transformer import _top_p_filter
                logits = _top_p_filter(logits, top_p)
            probs  = F.softmax(logits, dim=-1)
            next_t = torch.multinomial(probs, 1)  # [B, 1]

            generated_ids = torch.cat([generated_ids, next_t], dim=1)

            # 遇到 eos 停止
            if eos_token_id is not None and (next_t == eos_token_id).all():
                break

            # 下一步：只用新 token 做前向（简化：不缓存历史 KV）
            emb = self.llm.embed_tokens(next_t)  # [B, 1, H]
            for layer in self.llm.layers:
                emb, _, _ = layer(emb)
            emb    = self.llm.norm(emb)
            logits = self.llm.lm_head(emb[:, -1, :])  # [B, V]

        return generated_ids

    def save_pretrained(self, save_dir: str):
        """
        保存 VLM 各组件权重和配置。

        保存结构：
            save_dir/
              llm.pt           ← LLM state_dict
              projector.pt     ← Projector state_dict
              llm_config.json  ← LLMConfig
              vlm_config.json  ← VLMConfig
        注意：VisionEncoder 不保存（使用 HuggingFace 原始权重，可直接重新加载）
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.llm.state_dict(),       Path(save_dir) / "llm.pt")
        torch.save(self.projector.state_dict(), Path(save_dir) / "projector.pt")
        self.llm.config.save(str(Path(save_dir) / "llm_config.json"))
        self.vlm_cfg.save(str(Path(save_dir) / "vlm_config.json"))
        params = self.count_params()
        logger.info(f"VLM 保存: {save_dir} "
                    f"（total={params['total_M']:.2f}M, "
                    f"trainable={params['trainable_M']:.2f}M）")

    @classmethod
    def from_pretrained(cls, save_dir: str, map_location: str = "cpu") -> "VLM":
        """
        从保存目录加载 VLM 模型。

        参数:
            save_dir:     保存目录（含 llm.pt, projector.pt, *_config.json）
            map_location: 加载目标设备

        返回:
            VLM: 加载好的模型实例
        """
        # 加载配置
        llm_cfg = LLMConfig.load(str(Path(save_dir) / "llm_config.json"))
        vlm_cfg = VLMConfig.load(str(Path(save_dir) / "vlm_config.json"))

        # 重建 LLM 并加载权重
        llm = LLM(llm_cfg)
        llm.load_state_dict(
            torch.load(Path(save_dir) / "llm.pt",
                       map_location=map_location, weights_only=True)
        )

        # 重新加载 VisionEncoder（从 HuggingFace 或本地）
        vision_enc = VisionEncoder(vlm_cfg.vision_encoder, freeze=True)

        # 重建 Projector 并加载权重
        projector = VisionProjector(
            vlm_cfg.vision_hidden,
            llm_cfg.hidden_size,
            vlm_cfg.projector_type,
            vlm_cfg.num_image_tokens,
            vlm_cfg.num_raw_tokens,
        )
        projector.load_state_dict(
            torch.load(Path(save_dir) / "projector.pt",
                       map_location=map_location, weights_only=True)
        )

        model = cls(llm, vision_enc, projector, vlm_cfg, vlm_cfg.image_token_id)
        logger.info(f"VLM 加载: {save_dir}")
        return model
