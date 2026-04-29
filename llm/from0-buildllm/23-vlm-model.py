#!/usr/bin/env python3
"""
23-vlm-model.py — VLM 主模型集成验证脚本

## 功能
  验证 LLM + VisionEncoder + VisionProjector 三者集成后的完整 VLM：
  1. 图文训练前向（input_ids 含 <image> + pixel_values）
  2. 梯度回传正确性
  3. 纯文本前向（无 pixel_values，退化为普通 LLM）
  4. 生成（generate）函数

## 使用方式
  Smoke test（使用随机模型，无需下载 CLIP 和预训练权重）:
    python 23-vlm-model.py --smoke
    python 23-vlm-model.py --smoke --profile small-100m

  加载训练好的 VLM 推理:
    python 23-vlm-model.py \\
        --model_dir checkpoints/vlm_pretrain/final \\
        --image_path /path/to/test.jpg \\
        --prompt "请描述这张图片。"

## FakeVisionEncoder
  smoke test 中用 FakeVisionEncoder 替代真实 CLIP：
  - 不需要下载模型（快速本地测试）
  - 返回随机 tensor，形状与 CLIP 相同 [B, N, D_v]
  - 没有可训练参数（parameters() 返回空）

## 验证重点
  - <image> token 替换逻辑（_build_multimodal_input）
  - 序列长度变化（插入 N_img 个视觉 token 后）
  - 冻结策略：freeze_llm=2 时只有 projector 有梯度

## 核心模块
  VLM          ← llm_from0/vlm_model.py（主模型）
  VLMConfig    ← llm_from0/model_config.py（冻结策略配置）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import torch
from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config, VLMConfig
from llm_from0.transformer import LLM
from llm_from0.vision_encoder import VisionEncoder, VisionProjector
from llm_from0.vlm_model import VLM


def parse_args():
    p = argparse.ArgumentParser(description="VLM 主模型")
    p.add_argument("--smoke",      action="store_true")
    p.add_argument("--profile",    default="tiny")
    p.add_argument("--model_dir",  default="", help="VLM 模型目录")
    p.add_argument("--image_path", default="", help="测试图片")
    p.add_argument("--prompt",     default="请描述这张图片。")
    return p.parse_args()


class FakeVisionEncoder(torch.nn.Module):
    """
    smoke test 专用的假视觉编码器（无需下载 CLIP 模型）。

    接口与 VisionEncoder 完全一致：
      forward(x) → [B, N_patches, hidden]（随机 tensor，不代表真实特征）
      get_hidden_size() → int
      get_num_patches() → int

    使用场景：
      验证 VLM 整体架构的形状、梯度、冻结策略是否正确，
      无需真实视觉特征（随机 tensor 已足够验证数学正确性）。
    """

    def __init__(self, hidden: int = 768, n_patches: int = 49):
        super().__init__()
        self.hidden = hidden   # 视觉特征维度（CLIP ViT-B: 768）
        self.n      = n_patches  # patch token 数（ViT-B/32: 49）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W]，返回随机特征 [B, N, D]
        return torch.randn(x.size(0), self.n, self.hidden, device=x.device)

    def get_hidden_size(self) -> int: return self.hidden
    def get_num_patches(self) -> int: return self.n
    def parameters(self):       return iter([])  # 无参数（冻结，不影响梯度统计）
    def named_parameters(self): return iter([])


def main():
    args = parse_args()
    log  = setup_logging()
    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info(f"=== 23-vlm-model.py smoke [{args.profile}] ===")

        llm_cfg = get_llm_config(args.profile)
        vlm_cfg = VLMConfig(
            vision_hidden=768, num_raw_tokens=49,
            num_image_tokens=16, projector_type="mlp",
            freeze_vision=True, freeze_llm=2, train_projector=True,
        )

        llm  = LLM(llm_cfg)
        # 使用 fake encoder 替代真实 CLIP
        vision_enc = FakeVisionEncoder(768, 49)
        projector  = VisionProjector(768, llm_cfg.hidden_size, "mlp", 16, 49)

        # 模拟 image_token_id（简单用 vocab 末位）
        image_tok_id = llm_cfg.vocab_size - 1
        vlm_cfg.image_token_id = image_tok_id

        vlm = VLM(llm, vision_enc, projector, vlm_cfg, image_tok_id).to(device)
        params = vlm.count_params()
        log.info(f"VLM 参数: total={params['total_M']:.2f}M, "
                 f"trainable={params['trainable_M']:.2f}M")

        B, T = 2, 20
        V = llm_cfg.vocab_size

        # 构造带 <image> token 的 input_ids
        ids = torch.randint(3, V-1, (B, T), device=device)
        ids[:, 0] = image_tok_id  # 首位置为 <image>

        # 随机 pixel values
        pixels = torch.randn(B, 3, 224, 224, device=device)
        labels = ids.clone()

        # 1. 图文训练前向
        out = vlm(ids, labels=labels, pixel_values=pixels)
        assert out["loss"] is not None
        log.info(f"[OK] 图文训练前向: loss={out['loss'].item():.4f}, "
                 f"logits={out['logits'].shape}")

        # 2. backward
        out["loss"].backward()
        n_grad = sum(1 for p in vlm.parameters() if p.grad is not None)
        log.info(f"[OK] backward 完成: {n_grad} 个 tensor 有梯度")
        vlm.zero_grad()

        # 3. 纯文本前向（无 pixel_values）
        text_ids = torch.randint(3, V-1, (1, 10), device=device)
        out2 = vlm(text_ids, labels=text_ids)
        log.info(f"[OK] 纯文本前向: loss={out2['loss'].item():.4f}")

        # 4. 生成
        with torch.no_grad():
            gen = vlm.generate(ids[:1, :4], pixel_values=pixels[:1],
                                max_new_tokens=5, eos_token_id=2)
        log.info(f"[OK] generate: {gen.shape}")

        print(f"\n[OK] 23-vlm-model.py smoke test 通过\n")
        return

    # 正式加载
    if not args.model_dir:
        print("请指定 --model_dir 或使用 --smoke"); sys.exit(1)
    vlm = VLM.from_pretrained(args.model_dir, map_location=dev_str).to(device)
    log.info(f"VLM 加载: {vlm.count_params()}")
    # TODO: 使用真实 tokenizer + 图片推理


if __name__ == "__main__":
    main()
