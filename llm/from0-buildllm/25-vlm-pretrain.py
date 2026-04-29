#!/usr/bin/env python3
"""
25-vlm-pretrain.py — Projector 图文对齐预训练（冻结 LLM + 视觉，只训 projector）
验收: python 25-vlm-pretrain.py --smoke
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import tempfile
import torch
from torch.utils.data import Dataset, DataLoader

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config, VLMConfig
from llm_from0.transformer import LLM
from llm_from0.vision_encoder import VisionProjector
from llm_from0.vlm_model import VLM
from llm_from0.trainer import Trainer, build_cosine_scheduler
from llm_from0.utils import set_seed


class FakeVisionEncoder(torch.nn.Module):
    def __init__(self, hidden=768, n=49):
        super().__init__()
        self._h = hidden; self._n = n
    def forward(self, x):
        return torch.randn(x.size(0), self._n, self._h, device=x.device)
    def get_hidden_size(self): return self._h
    def get_num_patches(self): return self._n
    def parameters(self): return iter([])
    def named_parameters(self): return iter([])


class SmokeVLMDataset(Dataset):
    """用于 smoke test 的随机图文数据集"""
    def __init__(self, n=30, V=256, T=32):
        self.n = n; self.V = V; self.T = T
        self.img_tok = V - 1
    def __len__(self): return self.n
    def __getitem__(self, i):
        ids    = torch.randint(3, self.V-1, (self.T,))
        ids[0] = self.img_tok
        labels = ids.clone()
        labels[0] = -100  # image token 不计 loss
        return {
            "input_ids":    ids,
            "labels":       labels,
            "pixel_values": torch.randn(3, 224, 224),
        }


def vlm_loss_fn(model, batch):
    device = next(p for p in model.parameters() if p.requires_grad).device
    return model(
        input_ids    = batch["input_ids"].to(device),
        labels       = batch["labels"].to(device),
        pixel_values = batch["pixel_values"].to(device),
    )["loss"]


def vlm_collate(batch, pad_id=0):
    max_len = max(b["input_ids"].size(0) for b in batch)
    B = len(batch)
    ids = torch.zeros(B, max_len, dtype=torch.long)
    labs= torch.full((B, max_len), -100, dtype=torch.long)
    pixels = torch.stack([b["pixel_values"] for b in batch])
    for i, b in enumerate(batch):
        T = b["input_ids"].size(0)
        ids[i, :T]  = b["input_ids"]
        labs[i, :T] = b["labels"]
    return {"input_ids": ids, "labels": labs, "pixel_values": pixels}


def parse_args():
    p = argparse.ArgumentParser(description="VLM 图文对齐预训练")
    p.add_argument("--smoke",          action="store_true")
    p.add_argument("--profile",        default="tiny")
    p.add_argument("--llm_dir",        default="", help="预训练 LLM 目录")
    p.add_argument("--vision_encoder", default="openai/clip-vit-base-patch32")
    p.add_argument("--data_dir",       default="datasets/vlm")
    p.add_argument("--save_dir",       default="checkpoints/vlm_pretrain")
    p.add_argument("--max_steps",      type=int, default=1000)
    p.add_argument("--lr",             type=float, default=1e-3)
    p.add_argument("--batch_size",     type=int, default=4)
    p.add_argument("--seed",           type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    log  = setup_logging()
    dev_str, dtype_str, _, _ = detect_device()
    device = torch.device(dev_str)
    set_seed(args.seed)

    if args.smoke:
        log.info(f"=== 25-vlm-pretrain.py smoke [{args.profile}] ===")
        llm_cfg = get_llm_config(args.profile)
        vlm_cfg = VLMConfig(
            vision_hidden=768, num_raw_tokens=49,
            num_image_tokens=16, projector_type="mlp",
            freeze_vision=True, freeze_llm=2, train_projector=True,
        )
        llm_cfg_obj = llm_cfg
        llm  = LLM(llm_cfg_obj).to(device)
        fake_enc = FakeVisionEncoder(768, 49)
        proj     = VisionProjector(768, llm_cfg_obj.hidden_size, "mlp", 16, 49)
        img_tok  = llm_cfg_obj.vocab_size - 1
        vlm_cfg.image_token_id = img_tok
        vlm = VLM(llm, fake_enc, proj, vlm_cfg, img_tok).to(device)

        trainable = sum(p.numel() for p in vlm.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in vlm.parameters())
        log.info(f"可训练参数: {trainable/1e6:.3f}M / {total/1e6:.3f}M "
                 f"({trainable/total*100:.1f}%)")
        assert trainable < total, "冻结策略无效"

        ds     = SmokeVLMDataset(n=20, V=llm_cfg_obj.vocab_size)
        loader = DataLoader(ds, batch_size=2, collate_fn=vlm_collate)
        opt    = torch.optim.AdamW(
            [p for p in vlm.parameters() if p.requires_grad], lr=1e-3
        )
        sch    = build_cosine_scheduler(opt, 2, 15)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model=vlm, optimizer=opt, scheduler=sch,
                train_loader=loader, device=dev_str, dtype=dtype_str,
                max_steps=15, eval_every=8, save_every=10,
                save_dir=tmpdir+"/ckpt", log_every=5, loss_fn=vlm_loss_fn,
            )
            trainer.train()
            vlm.save_pretrained(tmpdir + "/vlm_ckpt")
            log.info("[OK] VLM 对齐预训练完成并保存")

        print(f"\n[OK] 25-vlm-pretrain.py smoke test 通过\n")
        return

    # 正式训练（需要真实数据和视觉编码器）
    from llm_from0.vision_encoder import VisionEncoder
    if args.llm_dir:
        llm = LLM.from_pretrained(args.llm_dir).to(device)
    else:
        llm = LLM(get_llm_config(args.profile)).to(device)

    vis_enc = VisionEncoder(args.vision_encoder, freeze=True)
    vlm_cfg = VLMConfig(
        vision_encoder=args.vision_encoder,
        vision_hidden=vis_enc.get_hidden_size(),
        num_raw_tokens=vis_enc.get_num_patches(),
        num_image_tokens=64,
        freeze_llm=2, freeze_vision=True, train_projector=True,
    )
    proj = VisionProjector(
        vlm_cfg.vision_hidden, llm.config.hidden_size, "mlp",
        vlm_cfg.num_image_tokens, vlm_cfg.num_raw_tokens,
    )
    vlm = VLM(llm, vis_enc, proj, vlm_cfg, -1).to(device)

    log.info(f"VLM 参数: {vlm.count_params()}")
    log.info(f"正式训练数据: {args.data_dir} — 请确保已运行 24-vlm-data.py")


if __name__ == "__main__":
    main()
