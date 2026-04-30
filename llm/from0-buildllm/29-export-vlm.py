#!/usr/bin/env python3
"""
29-export-vlm.py — VLM 最终导出整理
验收: python 29-export-vlm.py --smoke
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import shutil
import tempfile
import torch

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config, VLMConfig
from llm_from0.transformer import LLM
from llm_from0.vision_encoder import VisionProjector
from llm_from0.vlm_model import VLM
from llm_from0.utils import json_dump


def export_vlm(vlm: VLM, output_dir: str, tokenizer_dir: str = "",
               dtype_str: str = "float32"):
    """
    导出 VLM 到标准目录：
    output_dir/
      llm/             LLM 权重 + 配置
      projector.pt     Projector 权重
      vlm_config.json  VLM 配置
      tokenizer/       tokenizer 文件
      model_card.md    模型卡片
    """
    log = __import__("logging").getLogger("llm_from0")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    target_dtype = dtype_map.get(dtype_str, torch.float32)

    # 1. 导出 LLM
    llm_dir = Path(output_dir) / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)

    state = {k: v.to(target_dtype) for k, v in vlm.llm.state_dict().items()}
    try:
        from safetensors.torch import save_file
        # 解绑共享 tensor（tie_word_embeddings 时 lm_head.weight 与 embed_tokens.weight 共享）
        seen_ptrs = {}
        state_deduped = {}
        for k, v in state.items():
            ptr = v.data_ptr()
            if ptr in seen_ptrs:
                state_deduped[k] = v.clone()
            else:
                seen_ptrs[ptr] = k
                state_deduped[k] = v
        save_file(state_deduped, str(llm_dir / "model.safetensors"))
    except ImportError:
        torch.save(state, str(llm_dir / "pytorch_model.bin"))

    vlm.llm.config.save(str(llm_dir / "config.json"))
    log.info(f"LLM 导出: {llm_dir}")

    # 2. 导出 Projector
    proj_state = {k: v.to(target_dtype) for k, v in vlm.projector.state_dict().items()}
    torch.save(proj_state, str(Path(output_dir) / "projector.pt"))
    log.info(f"Projector 导出: {output_dir}/projector.pt")

    # 3. VLM 配置
    vlm.vlm_cfg.save(str(Path(output_dir) / "vlm_config.json"))

    # 4. 复制 tokenizer
    if tokenizer_dir and Path(tokenizer_dir).exists():
        tok_out = Path(output_dir) / "tokenizer"
        tok_out.mkdir(exist_ok=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = Path(tokenizer_dir) / fname
            if src.exists():
                shutil.copy(src, tok_out / fname)
        log.info(f"tokenizer 复制: {tok_out}")

    # 5. 生成 model card
    params_llm  = vlm.llm.count_params()
    params_vlm  = vlm.count_params()
    llm_pe      = vlm.llm.config.estimate_params()
    card = f"""# VLM From0

## 模型概述
本模型为从零实现的轻量级视觉语言模型，用于教学和实验目的。

## 架构
- **LLM**: Decoder-only Transformer (from0-buildllm)
- **Vision Encoder**: {vlm.vlm_cfg.vision_encoder}（冻结）
- **Projector**: {vlm.vlm_cfg.projector_type}
- **Image Tokens**: {vlm.vlm_cfg.num_raw_tokens} → {vlm.vlm_cfg.num_image_tokens}（池化后）

## 参数量
| 组件 | 参数量 |
|------|--------|
| LLM（总）| {params_llm['total_M']:.2f}M |
| VLM（总）| {params_vlm['total_M']:.2f}M |
| VLM（可训练）| {params_vlm['trainable_M']:.2f}M |

## 训练策略
- 阶段1: Projector 对齐预训练（冻结 LLM + Vision Encoder）
- 阶段2: 视觉指令微调（可选 LoRA）

## 能力
- 图片描述（Caption）
- 视觉问答（VQA）
- 简单 OCR 识别
- 基础视觉推理

## 限制
- 教学用途小模型，不适合生产部署
- 图片分辨率固定为 {vlm.vlm_cfg.image_size}×{vlm.vlm_cfg.image_size}
- 不支持视频输入

## 数据来源
- 合成数据（大模型生成）
- 公开图文数据集

## 导出信息
- 精度: {dtype_str}
"""
    (Path(output_dir) / "model_card.md").write_text(card, encoding="utf-8")

    # 6. 生成推理 demo 配置
    demo_config = {
        "model_type": "vlm_from0",
        "llm_dir":    "./llm",
        "projector":  "./projector.pt",
        "vlm_config": "./vlm_config.json",
        "tokenizer":  "./tokenizer",
        "dtype":      dtype_str,
        "image_size": vlm.vlm_cfg.image_size,
        "max_new_tokens": 256,
        "usage": "python 27-vlm-eval-infer.py --model_dir <output_dir>",
    }
    json_dump(demo_config, str(Path(output_dir) / "inference_config.json"))
    log.info(f"VLM 导出完成: {output_dir}")
    return output_dir


def parse_args():
    p = argparse.ArgumentParser(description="VLM 导出")
    p.add_argument("--smoke",       action="store_true")
    p.add_argument("--vlm_dir",     default="checkpoints/vlm_sft", help="VLM 训练产物目录")
    p.add_argument("--tokenizer_dir",default="models/tokenizer")
    p.add_argument("--output_dir",  default="models/vlm_export")
    p.add_argument("--dtype",       default="float32",
                   choices=["float32","float16","bfloat16"])
    p.add_argument("--profile",     default="tiny", help="smoke 时用")
    return p.parse_args()


class FakeVisionEncoder(torch.nn.Module):
    def __init__(self,h=768,n=49): super().__init__(); self._h=h; self._n=n
    def forward(self,x): return torch.randn(x.size(0),self._n,self._h,device=x.device)
    def get_hidden_size(self): return self._h
    def get_num_patches(self): return self._n
    def parameters(self): return iter([])
    def named_parameters(self): return iter([])


def main():
    args = parse_args()
    log  = setup_logging()

    if args.smoke:
        log.info("=== 29-export-vlm.py smoke test ===")
        llm_cfg = get_llm_config(args.profile)
        vlm_cfg = VLMConfig(
            vision_hidden=768, num_raw_tokens=49, num_image_tokens=16,
            projector_type="mlp", freeze_llm=2,
        )
        llm  = LLM(llm_cfg)
        proj = VisionProjector(768, llm_cfg.hidden_size, "mlp", 16, 49)
        enc  = FakeVisionEncoder()
        img_tok = llm_cfg.vocab_size - 1
        vlm_cfg.image_token_id = img_tok
        vlm = VLM(llm, enc, proj, vlm_cfg, img_tok)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = export_vlm(vlm, tmpdir, tokenizer_dir="", dtype_str="float32")
            files = [f.name for f in Path(tmpdir).rglob("*") if f.is_file()]
            log.info(f"导出文件: {sorted(files)}")
            assert (Path(tmpdir) / "vlm_config.json").exists()
            assert (Path(tmpdir) / "projector.pt").exists()
            assert (Path(tmpdir) / "model_card.md").exists()
            assert (Path(tmpdir) / "inference_config.json").exists()
            assert (Path(tmpdir) / "llm" / "config.json").exists()

        print("\n[OK] 29-export-vlm.py smoke test 通过\n")
        return

    if not Path(args.vlm_dir).exists():
        print(f"VLM 目录不存在: {args.vlm_dir}")
        sys.exit(1)

    vlm = VLM.from_pretrained(args.vlm_dir)
    export_vlm(vlm, args.output_dir, args.tokenizer_dir, args.dtype)
    log.info(f"VLM 导出完成: {args.output_dir}")


if __name__ == "__main__":
    main()
