"""
llm_from0/vlm_data.py
图文数据集处理：caption / VQA / OCR / 图文指令，支持 parquet/jsonl 格式。

## VLM 训练数据结构
  每条样本的标准格式：
    {
      "image_path":  "images/000001.jpg",   # 图像文件路径
      "messages":    [                       # 对话消息列表
          {"role": "user",      "content": "请描述这张图片。"},
          {"role": "assistant", "content": "图中是一只..."}
      ],
      "task_type":  "caption",              # 任务类型（用于按类型采样）
      "source":     "coco"                  # 数据来源标识
    }

## 支持的任务类型
  - caption:   图像描述（给图片生成文字说明）
  - vqa:       视觉问答（根据图片回答问题）
  - ocr:       图片文字识别
  - reasoning: 视觉推理（需要多步推理的问题）
  - general:   通用图文对话

## 数据加载流程
  1. 读取 jsonl/parquet 文件
  2. Schema 校验（image_path + messages 必须存在）
  3. 任务类型过滤（可选，只保留特定任务类型）
  4. __getitem__ 时：加载图像 → preprocess → tokenize messages → build label mask

## <image> Token 约定
  本项目在 tokenizer 中注册了特殊 token <image>。
  VLMDataset 在文本序列前插入 <image> token，
  VLM.forward() 中的 _build_multimodal_input() 会将其替换为视觉 embedding。
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

logger = logging.getLogger("llm_from0")

# ── 标准样本字段 ──────────────────────────────
# 每条样本至少需要这两个字段
REQUIRED_KEYS = ["image_path", "messages"]
# 支持的任务类型（不在此列表的样本会被过滤）
TASK_TYPES = ["caption", "vqa", "ocr", "reasoning", "general"]


class VLMDataset(Dataset):
    """
    图文训练 Dataset，从 JSONL 或 Parquet 文件加载图文样本。

    ## 设计特点
      - 在线加载图像（避免预先解码大量图片，节省存储）
      - 图像加载失败时自动回退为全零 tensor（健壮性）
      - 支持 image_base_dir 统一设置图片根目录
      - 在线 tokenize（灵活，max_text_len 可随时调整）

    参数:
        data_path:       数据文件路径（.jsonl 或 .parquet）
        tokenizer:       文本 tokenizer（需有 convert_tokens_to_ids("<image>")）
        image_processor: 图像预处理器（VisionEncoder.preprocess 或 CLIPImageProcessor）
        max_text_len:    最大文本 token 长度（超长截断，不含 <image> token）
        image_base_dir:  图像根目录前缀（image_path 不是绝对路径时使用）
        task_types:      允许的任务类型列表（None = 使用全部 TASK_TYPES）
    """

    def __init__(
        self,
        data_path:       str,
        tokenizer,
        image_processor,           # 图像预处理器（CLIPImageProcessor 或类似对象）
        max_text_len:    int  = 512,
        image_base_dir:  str  = "",
        task_types:      Optional[List[str]] = None,
    ):
        self.tokenizer       = tokenizer
        self.image_processor = image_processor
        self.max_text_len    = max_text_len
        self.image_base_dir  = image_base_dir
        self.task_types      = task_types or TASK_TYPES

        self.samples = self._load(data_path)
        logger.info(f"VLMDataset: {len(self.samples):,} 样本 ← {data_path}")

    def _load(self, path: str) -> List[dict]:
        """
        加载并过滤数据文件。

        步骤：
          1. 读取 jsonl 或 parquet 文件
          2. Schema 校验（必须包含 image_path 和 messages）
          3. 任务类型过滤

        参数:
            path: 数据文件路径

        返回:
            list: 有效样本列表
        """
        p = Path(path)
        raw = []

        if p.suffix == ".jsonl":
            # JSONL 格式：每行一个 JSON 对象（流式读取，内存友好）
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            raw.append(json.loads(line))
                        except json.JSONDecodeError as e:
                            logger.warning(f"跳过无效 JSON 行: {e}")

        elif p.suffix == ".parquet":
            # Parquet 格式（Hugging Face 数据集常用）
            try:
                import pandas as pd
                df = pd.read_parquet(path)
                raw = df.to_dict("records")  # DataFrame → list of dict
            except ImportError:
                raise ImportError(
                    "读取 .parquet 需要安装: pip install pandas pyarrow"
                )
        else:
            raise ValueError(
                f"不支持的格式: {p.suffix}，支持: .jsonl / .parquet"
            )

        # ── 过滤 ─────────────────────────────────
        valid = []
        bad = 0
        for s in raw:
            # Schema 校验：必须有 image_path 和 messages
            if "image_path" not in s or "messages" not in s:
                bad += 1
                continue
            # 任务类型过滤（不在允许列表中跳过）
            tt = s.get("task_type", "general")
            if tt not in self.task_types:
                continue
            valid.append(s)

        if bad > 0:
            logger.warning(f"Schema 过滤: {bad:,} 条不合格（缺少 image_path 或 messages）")
        return valid

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        加载第 idx 个样本，返回图文 tensor 字典。

        处理流程：
          1. 拼接 image_base_dir + image_path
          2. PIL 加载图像 → RGB → CLIPImageProcessor 预处理 → [3, H, W] tensor
          3. messages → ChatML 格式字符串 → tokenize → label mask
          4. 在文本序列前插入 <image> token id（约定图像在文本首部）

        图像加载失败时：
          返回全零 tensor [3, 224, 224]（而非抛出异常，保持 DataLoader 稳定）

        返回:
            dict 包含：
              - input_ids:    [T] long tensor（含 <image> 占位 token）
              - labels:       [T] long tensor（assistant 区域为真实 token，其余 -100）
              - pixel_values: [3, 224, 224] float tensor
              - task_type:    str（任务类型，用于分类统计）
        """
        s = self.samples[idx]

        # ── 图像加载与预处理 ──────────────────
        img_path = s["image_path"]
        # 如果配置了根目录，拼接完整路径
        if self.image_base_dir:
            img_path = str(Path(self.image_base_dir) / img_path)

        pixel_values = None
        try:
            from PIL import Image
            # 统一转为 RGB（处理 RGBA/灰度等格式）
            img = Image.open(img_path).convert("RGB")
            # 使用 image_processor 预处理（resize + crop + normalize）
            out = self.image_processor(images=img, return_tensors="pt")
            pixel_values = out["pixel_values"][0]  # 取第 0 个（batch dim 去掉）
        except Exception as e:
            logger.warning(f"图片加载失败 ({img_path}): {e}，使用零张量替代")
            # 回退：全零 tensor（模型仍能正常运行，只是视觉信息为空）
            pixel_values = torch.zeros(3, 224, 224)

        # ── 文本处理 ──────────────────────────
        from .sft_data import messages_to_text, build_labels_with_mask
        msgs = s["messages"]
        # 转换为 ChatML 格式字符串
        text = messages_to_text(msgs)
        # tokenize（截断到 max_text_len，留出 <image> token 的空间）
        ids  = self.tokenizer.encode(text, add_special_tokens=True)[:self.max_text_len]

        # ── 插入 <image> 占位 token ───────────
        # 约定：图像 token 放在文本序列的最前面
        # VLM.forward() 中会将此位置的 embedding 替换为视觉特征
        img_tok = self.tokenizer.convert_tokens_to_ids("<image>")
        if img_tok is not None and img_tok > 0:
            ids = [img_tok] + ids  # 在序列开头插入 <image>

        # ── 构建 label mask ───────────────────
        # 只有 assistant 回答部分参与 loss 计算，其余设为 -100
        labels = build_labels_with_mask(ids, self.tokenizer, msgs)

        return {
            "input_ids":    torch.tensor(ids,    dtype=torch.long),
            "labels":       torch.tensor(labels, dtype=torch.long),
            "pixel_values": pixel_values,
            "task_type":    s.get("task_type", "general"),  # 用于分类统计（不参与训练）
        }


def vlm_collate_fn(batch: list, pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """
    VLM DataLoader 的 collate 函数：将变长序列 pad 并堆叠图像。

    参数:
        batch:  __getitem__ 返回的样本列表
        pad_id: input_ids 的 padding token id

    返回:
        dict 包含：
          - input_ids:    [B, T_max] long tensor
          - labels:       [B, T_max] long tensor（pad 位置为 -100）
          - pixel_values: [B, 3, 224, 224] float tensor
    """
    max_len = max(b["input_ids"].size(0) for b in batch)
    B = len(batch)

    # input_ids：pad 0
    input_ids = torch.zeros(B, max_len, dtype=torch.long)
    # labels：pad -100（这些位置不计算 loss）
    labels    = torch.full((B, max_len), -100, dtype=torch.long)
    # 图像：直接堆叠（所有图像已统一为相同大小 [3, 224, 224]）
    pixel_values = torch.stack([b["pixel_values"] for b in batch])

    for i, b in enumerate(batch):
        T = b["input_ids"].size(0)
        input_ids[i, :T] = b["input_ids"]  # 左对齐
        labels[i, :T]    = b["labels"]

    return {
        "input_ids":    input_ids,
        "labels":       labels,
        "pixel_values": pixel_values,
        # task_type 是 str，不需要转 tensor，collate 时丢弃（训练不用）
    }


# ─────────────────────────────────────────────
# 数据格式转换工具
# ─────────────────────────────────────────────

def convert_to_vlm_jsonl(
    records:     List[dict],
    output_path: str,
    image_col:   str = "image",    # 源数据中图像路径的字段名
    caption_col: str = "caption",  # 源数据中文本描述的字段名
    task_type:   str = "caption",  # 任务类型标签
):
    """
    将简单 image-caption 对转换为标准 VLM JSONL 格式。

    输入格式（每条）：{"image": "path/to/img.jpg", "caption": "图片描述..."}
    输出格式（每条）：
      {
        "image_path": "path/to/img.jpg",
        "messages": [
          {"role": "user",      "content": "请描述这张图片。"},
          {"role": "assistant", "content": "图片描述..."}
        ],
        "task_type": "caption",
        "source": "..."
      }

    参数:
        records:     原始数据列表（list of dict）
        output_path: 输出 JSONL 文件路径
        image_col:   源数据中图像路径字段名
        caption_col: 源数据中描述文本字段名
        task_type:   任务类型标签（用于 VLMDataset 过滤）
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            img = r.get(image_col, "")
            cap = r.get(caption_col, "")
            # 转换为标准 messages 格式
            sample = {
                "image_path": img,
                "messages": [
                    {"role": "user",      "content": "请描述这张图片。"},
                    {"role": "assistant", "content": cap},
                ],
                "task_type": task_type,
                "source":    r.get("source", "unknown"),
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    logger.info(f"格式转换完成: {len(records):,} 条 → {output_path}")
