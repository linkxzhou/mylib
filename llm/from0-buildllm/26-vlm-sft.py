#!/usr/bin/env python3
"""
26-vlm-sft.py — 视觉指令微调（VQA/Caption/OCR）
验收: python 26-vlm-sft.py --smoke
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import tempfile
import torch
from torch.utils.data import DataLoader

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config, VLMConfig
from llm_from0.transformer import LLM
from llm_from0.vision_encoder import VisionProjector
from llm_from0.vlm_model import VLM
from llm_from0.trainer import Trainer, build_cosine_scheduler
from llm_from0.utils import set_seed

# 复用 25 的 smoke 工具
from importlib import import_module
_m25 = None


class FakeVisionEncoder(torch.nn.Module):
    def __init__(self, hidden=768, n=49):
        super().__init__()
        self._h=hidden; self._n=n
    def forward(self,x): return torch.randn(x.size(0),self._n,self._h,device=x.device)
    def get_hidden_size(self): return self._h
    def get_num_patches(self): return self._n
    def parameters(self): return iter([])
    def named_parameters(self): return iter([])


class SmokeVLMDataset(torch.utils.data.Dataset):
    def __init__(self, n=30, V=256, T=32):
        self.n=n; self.V=V; self.T=T; self.img_tok=V-1
    def __len__(self): return self.n
    def __getitem__(self, i):
        ids=torch.randint(3,self.V-1,(self.T,)); ids[0]=self.img_tok
        labels=ids.clone(); labels[0]=-100
        return {"input_ids":ids,"labels":labels,"pixel_values":torch.randn(3,224,224)}


def vlm_loss_fn(model, batch):
    dev = next(p for p in model.parameters() if p.requires_grad).device
    return model(input_ids=batch["input_ids"].to(dev),
                 labels=batch["labels"].to(dev),
                 pixel_values=batch["pixel_values"].to(dev))["loss"]


def vlm_collate(batch):
    ml=max(b["input_ids"].size(0) for b in batch); B=len(batch)
    ids=torch.zeros(B,ml,dtype=torch.long)
    labs=torch.full((B,ml),-100,dtype=torch.long)
    pixels=torch.stack([b["pixel_values"] for b in batch])
    for i,b in enumerate(batch):
        T=b["input_ids"].size(0); ids[i,:T]=b["input_ids"]; labs[i,:T]=b["labels"]
    return {"input_ids":ids,"labels":labs,"pixel_values":pixels}


def parse_args():
    p = argparse.ArgumentParser(description="VLM 视觉指令微调")
    p.add_argument("--smoke",          action="store_true")
    p.add_argument("--profile",        default="tiny")
    p.add_argument("--vlm_pretrain_dir",default="", help="VLM 对齐预训练产物目录")
    p.add_argument("--data_dir",       default="datasets/vlm")
    p.add_argument("--save_dir",       default="checkpoints/vlm_sft")
    p.add_argument("--freeze_llm",     type=int, default=1, choices=[0,1,2])
    p.add_argument("--train_lora",     action="store_true")
    p.add_argument("--max_steps",      type=int, default=1000)
    p.add_argument("--lr",             type=float, default=2e-4)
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
        log.info(f"=== 26-vlm-sft.py smoke [{args.profile}] ===")
        llm_cfg = get_llm_config(args.profile)
        vlm_cfg = VLMConfig(
            vision_hidden=768, num_raw_tokens=49, num_image_tokens=16,
            projector_type="mlp", freeze_vision=True,
            freeze_llm=args.freeze_llm, train_projector=True,
        )
        llm  = LLM(llm_cfg).to(device)
        proj = VisionProjector(768, llm_cfg.hidden_size, "mlp", 16, 49)
        enc  = FakeVisionEncoder(768, 49)
        img_tok = llm_cfg.vocab_size - 1
        vlm_cfg.image_token_id = img_tok
        vlm = VLM(llm, enc, proj, vlm_cfg, img_tok).to(device)

        trainable = sum(p.numel() for p in vlm.parameters() if p.requires_grad)
        log.info(f"可训练参数: {trainable/1e6:.3f}M (freeze_llm={args.freeze_llm})")

        ds     = SmokeVLMDataset(n=20, V=llm_cfg.vocab_size)
        loader = DataLoader(ds, batch_size=2, collate_fn=vlm_collate)
        opt    = torch.optim.AdamW(
            [p for p in vlm.parameters() if p.requires_grad], lr=2e-4
        )
        sch = build_cosine_scheduler(opt, 2, 15)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model=vlm, optimizer=opt, scheduler=sch,
                train_loader=loader, device=dev_str, dtype=dtype_str,
                max_steps=15, eval_every=8, save_every=10,
                save_dir=tmpdir+"/ckpt", log_every=5, loss_fn=vlm_loss_fn,
            )
            trainer.train()

            # 固定图片生成测试
            ids = torch.randint(3, llm_cfg.vocab_size-1, (1,4), device=device)
            ids[0,0] = img_tok
            pixels = torch.randn(1,3,224,224, device=device)
            with torch.no_grad():
                gen = vlm.generate(ids, pixel_values=pixels, max_new_tokens=5, eos_token_id=2)
            log.info(f"[OK] SFT 后生成: {gen.shape}")

        print(f"\n[OK] 26-vlm-sft.py smoke test 通过\n")


if __name__ == "__main__":
    main()
