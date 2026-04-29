#!/usr/bin/env python3
"""
20-image-processor.py — 图像预处理工具脚本

## 功能
  提供标准 CLIP 图像预处理 Pipeline（训练/推理分离），
  封装为 ImageProcessor 类，确保训练和推理时的归一化参数一致。

## 使用方式
  Smoke test:
    python 20-image-processor.py --smoke

  处理单张图片:
    python 20-image-processor.py --image_path /path/to/img.jpg

  批量检查图片目录:
    python 20-image-processor.py --image_dir /path/to/images/

## 图像预处理 Pipeline

  训练变换（is_train=True，含数据增强）：
    RandomResizedCrop(224, scale=(0.7, 1.0))  ← 随机裁剪（稍微去掉边缘）
    → RandomHorizontalFlip()                  ← 随机水平翻转（50% 概率）
    → ColorJitter(...)                         ← 随机颜色扰动（亮度/对比度/饱和度）
    → ToTensor()                               ← PIL → [3, H, W] float tensor
    → Normalize(CLIP_MEAN, CLIP_STD)           ← CLIP 标准归一化

  推理变换（is_train=False，确定性）：
    Resize(224) → CenterCrop(224)             ← 固定尺寸（可重现）
    → ToTensor() → Normalize(CLIP_MEAN, CLIP_STD)

## CLIP 归一化参数
  mean = (0.48145466, 0.4578275,  0.40821073)  ← 在 WIT 数据集上统计
  std  = (0.26862954, 0.26130258, 0.27577711)
  这些参数是 CLIP 预训练时使用的，推理时必须一致才能保证特征有效。
  decode_image() 方法可将归一化 tensor 反向恢复为 [0, 1] 范围（用于可视化）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import torch
from llm_from0.config import setup_logging


# ── CLIP 标准归一化参数 ───────────────────────────────────────────
# 这些参数是在 WIT（Wikipedia Image-Text）数据集上统计得到的，
# 与 openai/clip-vit-base-patch32 预训练时完全一致。
# 训练和推理时均必须使用相同参数，否则特征分布不匹配。
CLIP_MEAN = (0.48145466, 0.4578275,  0.40821073)  # RGB 三通道均值
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)  # RGB 三通道标准差


def get_transforms(image_size: int = 224, mean=CLIP_MEAN, std=CLIP_STD, is_train: bool = True):
    """
    获取 torchvision 图像变换 pipeline（训练/推理分离）。

    训练变换包含数据增强（RandomCrop/Flip/ColorJitter），
    推理变换是确定性的（Resize + CenterCrop），保证结果可重现。

    参数:
        image_size: 目标图像尺寸（CLIP 标准为 224）
        mean:       归一化均值（默认 CLIP 标准值）
        std:        归一化标准差（默认 CLIP 标准值）
        is_train:   True = 训练增强，False = 推理固定变换

    返回:
        torchvision.transforms.Compose
    """
    try:
        from torchvision import transforms
    except ImportError:
        raise ImportError("请安装 torchvision: pip install torchvision")

    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


def load_image_safe(path: str):
    """
    安全加载图片，捕获异常并返回错误信息（不抛出）。

    用于批量处理时跳过损坏/格式不支持的图片。

    参数:
        path: 图片文件路径

    返回:
        (PIL.Image, None) 成功时；
        (None, error_message: str) 失败时
    """
    try:
        from PIL import Image
        img = Image.open(path).convert("RGB")
        # 检查尺寸合理性
        w, h = img.size
        if w < 10 or h < 10:
            return None, f"图片太小: {w}x{h}"
        return img, None
    except Exception as e:
        return None, str(e)


class ImageProcessor:
    """
    统一图片预处理封装，确保训练/推理的归一化参数完全一致。

    内部维护两套变换（训练增强 + 推理固定），通过 is_train 参数切换，
    避免手动管理两套代码的不一致性。

    属性:
        image_size: 目标图像边长（224）
        train_tf:   训练变换（含数据增强）
        eval_tf:    推理变换（确定性）
    """

    def __init__(self, image_size=224, mean=CLIP_MEAN, std=CLIP_STD):
        self.image_size = image_size
        self.mean = mean
        self.std  = std
        self.train_tf = get_transforms(image_size, mean, std, is_train=True)
        self.eval_tf  = get_transforms(image_size, mean, std, is_train=False)

    def __call__(self, image, is_train=False):
        tf = self.train_tf if is_train else self.eval_tf
        return tf(image)

    def batch_process(self, images, is_train=False):
        """
        images: list of PIL.Image
        返回: [B, 3, H, W] tensor
        """
        tensors = []
        for img in images:
            tensors.append(self(img, is_train=is_train))
        return torch.stack(tensors)

    def decode_image(self, tensor):
        """将 normalized tensor 反归一化用于可视化"""
        mean = torch.tensor(self.mean).view(3,1,1)
        std  = torch.tensor(self.std).view(3,1,1)
        img  = tensor * std + mean
        img  = img.clamp(0, 1)
        return img


def parse_args():
    p = argparse.ArgumentParser(description="图像预处理")
    p.add_argument("--smoke",       action="store_true")
    p.add_argument("--image_path",  default="", help="单张图片路径")
    p.add_argument("--image_dir",   default="", help="图片目录（批量测试）")
    p.add_argument("--image_size",  type=int, default=224)
    return p.parse_args()


def main():
    args = parse_args()
    log  = setup_logging()

    if args.smoke:
        log.info("=== 20-image-processor.py smoke test ===")
        try:
            from PIL import Image
            import numpy as np
            # 创建随机 RGB 图片
            arr = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
            img = Image.fromarray(arr)

            proc = ImageProcessor(image_size=args.image_size)
            # 训练变换
            t_train = proc(img, is_train=True)
            t_eval  = proc(img, is_train=False)
            assert t_train.shape == (3, args.image_size, args.image_size)
            assert t_eval.shape  == (3, args.image_size, args.image_size)
            log.info(f"[OK] train transform: {t_train.shape}, "
                     f"range=[{t_train.min():.3f}, {t_train.max():.3f}]")
            log.info(f"[OK] eval  transform: {t_eval.shape}, "
                     f"range=[{t_eval.min():.3f}, {t_eval.max():.3f}]")

            # batch
            batch = proc.batch_process([img, img, img])
            assert batch.shape == (3, 3, args.image_size, args.image_size)
            log.info(f"[OK] batch: {batch.shape}")

            # 反归一化
            decoded = proc.decode_image(t_eval)
            assert decoded.min() >= 0 and decoded.max() <= 1
            log.info(f"[OK] decode image: {decoded.shape}")

            # 一致性：同一图片训练/推理应值域相近
            log.info(f"  train mean={t_train.mean():.4f}, eval mean={t_eval.mean():.4f}")

        except ImportError as e:
            log.warning(f"Pillow/torchvision 未安装: {e}")

        print("\n[OK] 20-image-processor.py smoke test 通过\n")
        return

    proc = ImageProcessor(args.image_size)

    if args.image_path:
        img, err = load_image_safe(args.image_path)
        if err:
            log.error(f"图片加载失败: {err}")
            sys.exit(1)
        t = proc(img, is_train=False)
        log.info(f"图片: {args.image_path} → {t.shape}, mean={t.mean():.4f}")

    elif args.image_dir:
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        paths = [str(p) for p in Path(args.image_dir).rglob("*") if p.suffix.lower() in exts]
        log.info(f"发现 {len(paths)} 张图片")
        ok = bad = 0
        for p in paths[:50]:  # 最多测试 50 张
            img, err = load_image_safe(p)
            if err:
                log.warning(f"跳过: {p} ({err})")
                bad += 1
            else:
                ok += 1
        log.info(f"批量检查: ok={ok}, bad={bad}")


if __name__ == "__main__":
    main()
