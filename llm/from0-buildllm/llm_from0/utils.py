"""
llm_from0/utils.py
通用工具函数集合：文件读写、文本清洗、去重、二进制 token 文件格式、随机种子等。

本模块是整个项目的"工具箱"，不依赖其他 llm_from0 子模块，可单独使用。

主要功能：
  - set_seed:         可重现实验的随机种子设置
  - iter_file/iter_dir: 流式读取各种格式文件（jsonl/json/txt/parquet/csv）
  - clean_text:       中文文本清洗（去控制字符、规范空白、去重复标点）
  - dedup_texts:      基于 SHA1 的精确去重
  - save/load_tokens_bin: 自定义 .bin 格式（带 magic header，用于预训练数据存储）
  - json_dump/json_load:  带自动目录创建的 JSON 工具
"""
import hashlib
import json
import logging
import os
import random
import re
import struct
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Union

import numpy as np

logger = logging.getLogger("llm_from0")

# ─────────────────────────────────────────────
# 随机种子
# ─────────────────────────────────────────────

def set_seed(seed: int = 42):
    """
    设置全局随机种子，确保实验可重现。

    覆盖范围：Python random、NumPy、PyTorch（CPU + CUDA）
    注意：无法完全消除 GPU 并行的非确定性，但可大幅降低随机性。

    参数:
        seed: 随机种子值，默认 42
    """
    random.seed(seed)          # Python 内置 random 模块
    np.random.seed(seed)       # NumPy 随机数生成器
    try:
        import torch
        torch.manual_seed(seed)        # PyTorch CPU 随机数
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)  # 所有 CUDA 设备
        # 可选：让 CUDA 操作确定性（速度会稍慢）
        # torch.backends.cudnn.deterministic = True
    except ImportError:
        pass  # 未安装 PyTorch 时跳过


# ─────────────────────────────────────────────
# 文件系统工具
# ─────────────────────────────────────────────

def safe_mkdir(*paths: str):
    """
    批量创建目录，已存在不报错，自动创建多级目录。

    参数:
        *paths: 要创建的目录路径（支持多个）

    示例:
        safe_mkdir("outputs", "checkpoints/pretrain", "logs")
    """
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def json_dump(obj, path: str, ensure_ascii: bool = False, indent: int = 2):
    """
    将对象序列化为 JSON 文件，自动创建父目录。

    参数:
        obj:          要序列化的对象（dict/list/int/float/str 等）
        path:         输出文件路径
        ensure_ascii: False = 允许 Unicode（中文不会被转义）
        indent:       JSON 缩进空格数
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=ensure_ascii, indent=indent)


def json_load(path: str):
    """从 JSON 文件加载对象"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_file_lines(path: str) -> int:
    """
    快速统计文件行数（以二进制模式读取，不解码字符，速度快）。

    用途：在流式处理前先统计总行数，用于进度显示。
    """
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


# ─────────────────────────────────────────────
# 流式文件读取（支持多种格式）
# ─────────────────────────────────────────────

def iter_jsonl(path: str) -> Iterator[dict]:
    """
    流式逐行读取 JSONL 文件（每行一个 JSON 对象）。

    特点：
      - 惰性加载，内存占用 O(1)（适合大文件）
      - 自动跳过空行和解析失败的行，并记录警告

    参数:
        path: .jsonl 文件路径

    Yields:
        dict: 每行解析后的 JSON 对象
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"跳过无效 JSON 行 ({path}): {e}")


def iter_json(path: str) -> Iterator[dict]:
    """
    读取整个 JSON 文件（支持 JSON 数组和单对象）。

    若文件内容是 JSON 数组，逐元素 yield；
    若是单个 JSON 对象，直接 yield。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        yield from data
    else:
        yield data


def iter_txt(path: str) -> Iterator[str]:
    """
    逐行读取纯文本文件，自动去除行尾换行符，跳过空行。

    用于处理每行一篇文章的简单文本语料。
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                yield line


def iter_file(path: str) -> Iterator[Union[dict, str]]:
    """
    根据文件后缀自动分发到对应的读取函数。

    支持格式：
      .jsonl → iter_jsonl（每行一个 dict）
      .json  → iter_json（整个文件，list 则逐元素 yield）
      .txt/.md → iter_txt（每行一个字符串）
      .parquet → pandas 读取（需安装 pandas + pyarrow）
      .csv   → csv.DictReader（每行一个 dict）

    参数:
        path: 文件路径

    Yields:
        dict 或 str：根据文件格式而定
    """
    p = Path(path)
    if p.suffix == ".jsonl":
        yield from iter_jsonl(path)
    elif p.suffix == ".json":
        yield from iter_json(path)
    elif p.suffix in (".txt", ".md"):
        yield from iter_txt(path)
    elif p.suffix == ".parquet":
        try:
            import pandas as pd
            df = pd.read_parquet(path)
            # pandas DataFrame → 逐行 dict
            for _, row in df.iterrows():
                yield row.to_dict()
        except ImportError:
            raise ImportError("读取 .parquet 需要安装: pip install pandas pyarrow")
    elif p.suffix == ".csv":
        import csv
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            yield from reader
    else:
        raise ValueError(f"不支持的文件格式: {p.suffix}，"
                         f"支持: .jsonl .json .txt .md .parquet .csv")


def iter_dir(dir_path: str, ext: Optional[str] = None) -> Iterator[Union[dict, str]]:
    """
    递归遍历目录下的所有文件，逐条 yield 内容。

    参数:
        dir_path: 目录路径
        ext:      文件扩展名过滤（如 ".jsonl"），None = 不过滤

    注意：文件按字典序（sorted）处理，保证顺序可重现。
    """
    for fp in sorted(Path(dir_path).rglob("*")):
        if fp.is_file():
            if ext and fp.suffix != ext:
                continue  # 过滤不匹配的扩展名
            try:
                yield from iter_file(str(fp))
            except Exception as e:
                logger.warning(f"跳过文件 {fp}: {e}")


# ─────────────────────────────────────────────
# 文本清洗
# ─────────────────────────────────────────────

# 预编译正则，避免重复编译开销
_RE_WHITESPACE    = re.compile(r"\s+")                        # 连续空白（含换行）
_RE_REPEAT_PUNCT  = re.compile(r"([！？。，、；：…]{2,})")   # 重复中文标点
_RE_CTRL_CHARS    = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")  # ASCII 控制字符


def clean_text(
    text: str,
    min_len: int = 10,
    max_len: int = 100_000,
    normalize_whitespace: bool = True,
    remove_repeat_punct: bool = True,
) -> Optional[str]:
    """
    基础中文文本清洗，返回 None 表示该文本被过滤掉。

    清洗步骤：
      1. 类型检查（非 str 直接过滤）
      2. 去除 ASCII 控制字符（如 \x00 空字符、\x1b 转义符）
      3. 规范化连续空白为单个空格（可选）
      4. 去除重复中文标点（如 "!!!!" → "!"）（可选）
      5. 长度过滤（小于 min_len 或大于 max_len 被过滤）

    参数:
        text:                要清洗的文本
        min_len:             最小字符长度（过短则过滤）
        max_len:             最大字符长度（过长则过滤）
        normalize_whitespace: 是否将连续空白合并为单个空格
        remove_repeat_punct: 是否简化重复中文标点

    返回:
        str: 清洗后的文本，None 表示被过滤
    """
    if not isinstance(text, str):
        return None
    # 去除 ASCII 控制字符（\x00-\x08 等会导致编码问题）
    text = _RE_CTRL_CHARS.sub("", text)
    # 规范化空白（将 \t \n \r 等多个空白合并为一个空格）
    if normalize_whitespace:
        text = _RE_WHITESPACE.sub(" ", text).strip()
    # 简化重复标点（如 "……" → "…"）
    if remove_repeat_punct:
        text = _RE_REPEAT_PUNCT.sub(r"\1", text)
    # 长度过滤
    if len(text) < min_len or len(text) > max_len:
        return None
    return text


def filter_texts(
    texts: Iterable[str],
    min_len: int = 10,
    max_len: int = 100_000,
) -> Iterator[str]:
    """
    批量清洗文本流，记录过滤统计信息。

    参数:
        texts:   文本迭代器
        min_len: 最小长度
        max_len: 最大长度

    Yields:
        str: 通过过滤的清洗后文本
    """
    total = filtered = 0
    for t in texts:
        total += 1
        result = clean_text(t, min_len=min_len, max_len=max_len)
        if result is None:
            filtered += 1
        else:
            yield result
    if total > 0:
        logger.info(f"文本过滤: 总计 {total:,}, "
                    f"过滤 {filtered:,} ({filtered/total*100:.1f}%)")


# ─────────────────────────────────────────────
# 文本去重
# ─────────────────────────────────────────────

def sha1_hash(text: str) -> str:
    """计算文本的 SHA1 哈希值（用于精确去重）"""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def dedup_texts(texts: Iterable[str]) -> Iterator[str]:
    """
    基于 SHA1 哈希的精确去重（完全重复文本）。

    内存复杂度：O(N_unique)，每个唯一文本存储一个 40 字节的 SHA1 字符串。

    注意：对于近似重复（语义相似但字面不同），需要使用 MinHash/LSH 等方法，
    此处只处理完全相同的文本。

    参数:
        texts: 文本迭代器

    Yields:
        str: 第一次出现的文本（重复文本跳过）
    """
    seen = set()     # 已见过的 SHA1 哈希集合
    total = dup = 0
    for t in texts:
        total += 1
        h = sha1_hash(t)
        if h in seen:
            dup += 1   # 重复，跳过
        else:
            seen.add(h)
            yield t
    if total > 0:
        logger.info(f"去重: 总计 {total:,}, 重复 {dup:,} ({dup/total*100:.1f}%)")


def ngram_repetition_score(text: str, n: int = 3) -> float:
    """
    计算文本的 n-gram 重复度（0~1），值越大说明重复越严重。

    用于过滤"水文"（大量重复短语的低质量文本）。

    计算方式：1 - (唯一 n-gram 数 / 总 n-gram 数)

    参数:
        text: 输入文本
        n:    n-gram 的 n 值（默认 3）

    返回:
        float: 重复度，0 = 无重复，1 = 完全重复
    """
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    return 1.0 - len(set(ngrams)) / len(ngrams)


# ─────────────────────────────────────────────
# Binary Token 文件格式 (.bin)
#
# 自定义 .bin 格式，用于存储预处理后的 token id 序列。
# 格式结构（大端/小端均使用 little-endian）：
#   字节 0-3:   magic number = b"TKNB"（4字节，用于文件格式校验）
#   字节 4-7:   dtype_code（uint32，目前只有 DTYPE_UINT16 = 1）
#   字节 8-11:  seq_len（uint32，训练时的 block_size；0 = 不指定）
#   字节 12+:   token ids，连续存储的 uint16 序列
#
# 选择 uint16 的原因：词表 <= 65535，比 int32 节省 50% 空间
# ─────────────────────────────────────────────

MAGIC       = b"TKNB"    # Token Binary，文件魔数
DTYPE_UINT16 = 1         # 数据类型编码（当前只支持 uint16）


def save_tokens_bin(token_ids: np.ndarray, path: str, seq_len: int = 0):
    """
    将 token id 数组保存为 .bin 文件（带 magic header）。

    参数:
        token_ids: 1D numpy 数组（会自动转为 uint16）
        path:      输出文件路径（自动创建父目录）
        seq_len:   训练时的 block_size（保存在 header 中，0 = 不指定）

    注意：uint16 最大值为 65535，词表不能超过此限制。
    """
    if token_ids.dtype != np.uint16:
        token_ids = token_ids.astype(np.uint16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC)                           # 4字节魔数
        f.write(struct.pack("<I", DTYPE_UINT16)) # 4字节数据类型
        f.write(struct.pack("<I", seq_len))      # 4字节 seq_len
        f.write(token_ids.tobytes())             # token ids 二进制数据
    logger.info(f"保存 tokens: {len(token_ids):,} tokens → {path}")


def load_tokens_bin(path: str) -> tuple:
    """
    从 .bin 文件加载 token ids 和 seq_len。

    参数:
        path: .bin 文件路径

    返回:
        tuple: (token_ids: uint16 numpy 数组, seq_len: int)

    异常:
        ValueError: 文件 magic 不匹配（文件损坏或格式错误）
    """
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError(f"无效的 .bin 文件（magic 不匹配）: {path}")
        dtype_code = struct.unpack("<I", f.read(4))[0]  # 数据类型编码（当前忽略）
        seq_len    = struct.unpack("<I", f.read(4))[0]  # 保存的 block_size
        data = f.read()                                  # 所有 token id 字节
    # copy() 确保返回的数组在内存中是连续的（mmap 读取可能返回只读视图）
    arr = np.frombuffer(data, dtype=np.uint16).copy()
    logger.info(f"加载 tokens: {len(arr):,} tokens ← {path}")
    return arr, seq_len


def append_tokens_bin(token_ids: np.ndarray, path: str):
    """
    向已有 .bin 文件追加 token ids（跳过 header 直接追加到文件末尾）。

    若文件不存在，则调用 save_tokens_bin 创建新文件。
    用于分块写入大型预训练数据集（避免一次性加载全部数据到内存）。

    参数:
        token_ids: 要追加的 token id 数组
        path:      目标 .bin 文件路径
    """
    if not Path(path).exists():
        # 文件不存在，创建新文件（带 header）
        save_tokens_bin(token_ids, path)
        return
    if token_ids.dtype != np.uint16:
        token_ids = token_ids.astype(np.uint16)
    # 直接追加二进制数据（跳过 header）
    with open(path, "ab") as f:
        f.write(token_ids.tobytes())


# ─────────────────────────────────────────────
# Schema 校验
# ─────────────────────────────────────────────

def check_schema(sample: dict, required_keys: List[str]) -> bool:
    """
    检查字典是否包含所有必需字段。

    参数:
        sample:        要检查的字典
        required_keys: 必需字段列表

    返回:
        bool: True = 全部字段存在，False = 缺少至少一个字段
    """
    for k in required_keys:
        if k not in sample:
            return False
    return True


def validate_samples(samples: Iterable[dict], required_keys: List[str]) -> Iterator[dict]:
    """
    批量校验字典样本，过滤掉缺少必需字段的样本，并记录统计。

    参数:
        samples:       样本迭代器
        required_keys: 必需字段列表

    Yields:
        dict: 通过校验的样本
    """
    total = bad = 0
    for s in samples:
        total += 1
        if check_schema(s, required_keys):
            yield s
        else:
            bad += 1
    if total > 0:
        logger.info(f"Schema 校验: 总计 {total:,}, "
                    f"不合格 {bad:,} ({bad/total*100:.1f}%)")
