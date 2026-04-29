"""
llm_from0/pretrain_data.py
预训练数据处理 Pipeline：读取 → 清洗 → Tokenize → 拼接 → 切块 → 保存 .bin 文件。

## 预训练数据 Pipeline 概述
  原始文本语料（jsonl/txt/parquet 等）
      ↓  iter_file / iter_dir（多格式流式读取）
      ↓  clean_text（去控制字符、规范空白）
      ↓  dedup_texts（SHA1 精确去重）
      ↓  _tokenize_texts（tokenize + bos/eos + 拼接成长序列 + 切 block_size 块）
      ↓  shuffle + train/valid split
      ↓  save_tokens_bin → train.bin, valid.bin, meta.json

## 为什么要拼接再切块？
  - 语言模型预训练希望每个训练样本都是"满的"（block_size 个 token）
  - 短文章 tokenize 后长度不足，将多篇文章拼接（用 bos/eos 分隔）再切块
  - 切块后尾部不足的 token 直接丢弃（少量损失，标准做法）

## .bin 文件格式
  见 utils.py 中 MAGIC + dtype_code + seq_len + uint16 token ids

## PretrainDataset
  使用 mmap 方式读取 .bin 文件，避免把几十 GB 数据全加载到内存。
  每个样本 (x, y) 是相邻的两个 block_size 切片（next-token prediction）。
"""
import json
import logging
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional

import numpy as np

from .utils import (append_tokens_bin, clean_text, dedup_texts,
                    iter_file, iter_dir, save_tokens_bin, set_seed)

logger = logging.getLogger("llm_from0")


def _tokenize_texts(
    texts: Iterable[str],
    tokenizer,
    block_size: int,
    add_bos: bool = True,
    add_eos: bool = True,
) -> Iterator[np.ndarray]:
    """
    将文本流 tokenize 后拼接成长序列，再切成 block_size 大小的 uint16 数组。

    ## 为什么拼接再切？
      单篇文章往往 <<< block_size，如果每篇单独 pad 会浪费大量计算。
      拼接方案：将多篇文章的 token 放入一个大 buffer，满 block_size 就切一块，
      尾部丢弃（通常 < 0.1% 数据损失）。

    ## bos/eos 的作用
      - bos（begin of sequence）：让模型知道一篇新文章开始了
      - eos（end of sequence）：让模型学会在适当时机停止生成

    参数:
        texts:      文本迭代器（已清洗）
        tokenizer:  拥有 encode 方法的 tokenizer（HuggingFace 或自定义）
        block_size: 每块的 token 数（= 训练时的 max_seq_len）
        add_bos:    是否在每篇文章前加 bos token
        add_eos:    是否在每篇文章后加 eos token

    Yields:
        np.ndarray: shape [block_size]，uint16 类型的 token id 块
    """
    # 获取特殊 token id（回退到 1/2）
    bos_id = getattr(tokenizer, "bos_token_id", None) or 1
    eos_id = getattr(tokenizer, "eos_token_id", None) or 2

    buffer: List[int] = []   # 累积未输出的 token（等待凑满 block_size）
    total_tokens = 0          # 统计总 token 数（用于日志）

    for text in texts:
        # tokenize 当前文本（不加 special tokens，手动控制 bos/eos）
        ids = tokenizer.encode(text, add_special_tokens=False)
        if add_bos:
            ids = [bos_id] + ids   # 文章开头加 bos
        if add_eos:
            ids = ids + [eos_id]   # 文章结尾加 eos
        buffer.extend(ids)
        total_tokens += len(ids)

        # 每当 buffer 积累到 >= block_size，就切出一块并 yield
        while len(buffer) >= block_size:
            chunk = np.array(buffer[:block_size], dtype=np.uint16)
            buffer = buffer[block_size:]  # 移除已切出的部分
            yield chunk

    # 尾部不足一个 block_size 的 token 直接丢弃
    # 这是标准做法（同 GPT-2、LLaMA 预处理），损失通常 < 0.1%
    logger.info(f"tokenize 完成: 总计 {total_tokens:,} tokens，"
                f"尾部丢弃 {len(buffer)} tokens")


def process_pretrain_data(
    input_paths: List[str],
    output_dir: str,
    tokenizer,
    block_size: int = 1024,
    valid_ratio: float = 0.002,
    max_samples: Optional[int] = None,
    min_text_len: int = 20,
    max_text_len: int = 50_000,
    seed: int = 42,
    text_field: str = "text",
) -> Optional[dict]:
    """
    完整预训练数据处理 Pipeline，生成 train.bin、valid.bin 和 meta.json。

    ## Pipeline 各步骤
      1. 多路径流式读取（支持 jsonl/json/txt/parquet/csv 及目录递归）
      2. 提取文本字段（自动尝试 text_field / content / 直接字符串）
      3. 文本清洗（clean_text）：去控制字符、规范空白、长度过滤
      4. 精确去重（dedup_texts）：SHA1 去除完全相同的文本
      5. tokenize + bos/eos + 拼接 + 切 block_size 块
      6. shuffle（打乱块顺序）+ train/valid 分割
      7. 保存为 .bin 二进制格式

    参数:
        input_paths:  输入文件或目录路径列表（支持多个不同格式混合）
        output_dir:   输出目录（将创建 train.bin, valid.bin, meta.json）
        tokenizer:    tokenizer 实例（需有 encode 方法和 bos/eos_token_id 属性）
        block_size:   训练样本的 token 序列长度（= max_seq_len）
        valid_ratio:  验证集比例（默认 0.2%，预训练通常只需很小的验证集）
        max_samples:  处理的最大文本数量（None = 处理全部）
        min_text_len: 文本最小字符数（过短过滤）
        max_text_len: 文本最大字符数（过长过滤，防止单篇文章占用太多 buffer）
        seed:         随机种子（控制 shuffle 和 split 可重现）
        text_field:   JSON 对象中文本字段名（如 "text"/"content"）

    返回:
        dict: 处理统计信息（train/valid token 数、块数等），失败时返回 None
    """
    set_seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── 步骤 1-4：读取、提取文本、清洗、去重 ──────────
    def _raw_texts() -> Iterator[str]:
        """流式读取并预处理文本"""
        count = 0
        for path in input_paths:
            p = Path(path)
            # 目录：递归读取所有子文件；文件：直接读取
            src = iter_dir(str(p)) if p.is_dir() else iter_file(str(p))
            for item in src:
                if max_samples and count >= max_samples:
                    return
                # 提取文本字段（兼容多种 JSON schema）
                if isinstance(item, dict):
                    text = (item.get(text_field, "")
                            or item.get("content", "")
                            or "")
                else:
                    text = str(item)
                # 清洗过滤
                cleaned = clean_text(text, min_len=min_text_len, max_len=max_text_len)
                if cleaned:
                    count += 1
                    yield cleaned

    raw    = _raw_texts()
    deduped = dedup_texts(raw)  # SHA1 精确去重

    # ── 步骤 5：tokenize + 切块 ──────────────────────
    # list() 会把所有块加载到内存，适合中等数据集（< 100GB）
    # 大型数据集（百 GB+）建议改用流式写入（append_tokens_bin）
    chunks = list(_tokenize_texts(deduped, tokenizer, block_size))

    if not chunks:
        logger.error("没有生成任何 token 块，请检查输入数据和 tokenizer！")
        return None

    logger.info(f"总块数: {len(chunks):,}（每块 {block_size} tokens）")

    # ── 步骤 6：shuffle + train/valid 分割 ───────────
    rng = np.random.default_rng(seed)
    rng.shuffle(chunks)  # 打乱顺序，使验证集分布均匀

    # 至少保留 1 块给验证集
    n_valid = max(1, int(len(chunks) * valid_ratio))
    valid_chunks = chunks[:n_valid]
    train_chunks = chunks[n_valid:]

    logger.info(f"分割: train={len(train_chunks):,} 块, valid={len(valid_chunks):,} 块")

    # ── 步骤 7：保存为 .bin 格式 ──────────────────────
    # np.concatenate 将所有块拼接为一个大数组再保存
    train_arr = np.concatenate(train_chunks)  # [N_train * block_size]
    valid_arr = np.concatenate(valid_chunks)  # [N_valid * block_size]

    train_path = str(Path(output_dir) / "train.bin")
    valid_path = str(Path(output_dir) / "valid.bin")
    save_tokens_bin(train_arr, train_path, seq_len=block_size)
    save_tokens_bin(valid_arr, valid_path, seq_len=block_size)

    # 保存 meta 信息（用于后续脚本读取配置）
    meta = {
        "block_size":    block_size,
        "train_tokens":  int(len(train_arr)),
        "valid_tokens":  int(len(valid_arr)),
        "train_blocks":  len(train_chunks),
        "valid_blocks":  len(valid_chunks),
        "vocab_size":    getattr(tokenizer, "vocab_size", None),
    }
    with open(Path(output_dir) / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"数据处理完成: "
                f"train={len(train_arr):,} tokens, "
                f"valid={len(valid_arr):,} tokens")
    return meta


# ─────────────────────────────────────────────
# PyTorch Dataset（用于 DataLoader）
# ─────────────────────────────────────────────

class PretrainDataset:
    """
    从 .bin 文件中按需读取 token 块的 Dataset。

    ## 实现思路
      - 将整个 .bin 文件的 token 数组加载到内存（numpy array）
      - 通过索引计算偏移量，按需切片（避免每次 I/O）
      - 样本对 (x, y) 是相邻偏移 1 的两个切片：
          x = tokens[start : start+block_size]
          y = tokens[start+1 : start+block_size+1]
        这是 next-token prediction 的标准做法

    ## 注意
      - 不使用 mmap（数据量小时加载到内存更快）
      - 若 block_size 与保存时不同，优先使用保存时的 block_size
      - 最后一个位置若越界会 pad 0（通常不发生，因为 block_size 整除）

    参数:
        bin_path:   .bin 文件路径（由 process_pretrain_data 生成）
        block_size: 训练序列长度（若与保存时不一致，会用保存时的值）
    """

    def __init__(self, bin_path: str, block_size: int):
        from .utils import load_tokens_bin
        tokens, saved_bs = load_tokens_bin(bin_path)
        # 优先用保存时记录的 block_size（0 表示未指定，则用传入值）
        self.block_size = block_size if saved_bs == 0 else saved_bs
        self.tokens = tokens  # uint16 numpy 数组，整个数据集在内存中
        # 可用的训练样本数 = 总 token 数 // block_size
        # 注意：这里用整除，尾部不足 block_size 的 token 不作为样本
        self.n = len(tokens) // self.block_size

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        """
        返回第 idx 个训练样本 (x, y)。

        x: 输入序列 [block_size]，从 tokens[start] 开始
        y: 标签序列 [block_size]，从 tokens[start+1] 开始（右移一位）

        这样 x[i] 对应的标签是 x[i+1]，即预测下一个 token。
        """
        import torch
        import torch.nn.functional as F

        start = idx * self.block_size
        # 输入 x：[start, start+block_size)
        x = torch.from_numpy(
            self.tokens[start: start + self.block_size].astype(np.int64)
        )
        # 标签 y：[start+1, start+block_size+1)（比 x 右移 1 位）
        y_arr = self.tokens[start + 1: start + self.block_size + 1].astype(np.int64)
        y = torch.from_numpy(y_arr)

        # 若最后一个位置超出数组边界（极少发生），用 0 补齐
        if len(y) < self.block_size:
            y = F.pad(y, (0, self.block_size - len(y)), value=0)

        return x, y
