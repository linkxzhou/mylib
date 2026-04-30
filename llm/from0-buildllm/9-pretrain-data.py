#!/usr/bin/env python3
"""
9-pretrain-data.py — 预训练数据处理

## 功能
  将原始文本语料处理为 LLM 预训练格式（.bin 文件）：
  - 支持 jsonl/json/txt/parquet/csv 及目录递归读取
  - 文本清洗（去控制字符、规范空白）、精确去重（SHA1）
  - tokenize + bos/eos + 拼接成长序列 + 切 block_size 块
  - 输出 train.bin、valid.bin、meta.json

## 使用方式
  # smoke test（生成随机 token 样本）
  python 9-pretrain-data.py --smoke

  # 从目录或文件处理真实数据
  python 9-pretrain-data.py \\
      --input datasets/pretrain/ \\
      --output datasets/pretrain_bin/ \\
      --tokenizer_dir models/tokenizer \\
      --block_size 1024

  # 小规模测试（限制样本数）
  python 9-pretrain-data.py \\
      --input datasets/pretrain/ \\
      --output datasets/pretrain_bin/ \\
      --tokenizer_dir models/tokenizer \\
      --max_samples 100

## 核心逻辑
  llm_from0/pretrain_data.py：process_pretrain_data、PretrainDataset
"""
import sys
import json
import argparse
import tempfile
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from llm_from0.config import setup_logging
from llm_from0.pretrain_data import process_pretrain_data, PretrainDataset
from llm_from0.utils import save_tokens_bin, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="预训练数据处理")
    p.add_argument("--smoke",         action="store_true", help="快速 smoke test（无需真实数据）")
    p.add_argument("--input",         nargs="+", default=[], help="输入文件或目录路径列表")
    p.add_argument("--output",        default="datasets/pretrain_bin", help="输出目录")
    p.add_argument("--tokenizer_dir", default="models/tokenizer", help="tokenizer 目录")
    p.add_argument("--block_size",    type=int, default=1024, help="训练序列长度")
    p.add_argument("--text_field",    default="text", help="JSON 中文本字段名")
    p.add_argument("--max_samples",   type=int, default=0, help="限制样本数（0=不限）")
    p.add_argument("--valid_ratio",   type=float, default=0.002, help="验证集比例")
    return p.parse_args()


def smoke_test(log):
    """用随机 token 验证 PretrainDataset 读写流程"""
    log.info("=== 9-pretrain-data.py smoke test ===")

    set_seed(42)
    block_size = 64
    n_blocks = 100

    with tempfile.TemporaryDirectory() as tmpdir:
        # 生成随机 token 块模拟处理结果
        blocks = [np.random.randint(0, 4096, size=block_size, dtype=np.uint16)
                  for _ in range(n_blocks)]

        train_blocks = blocks[:80]
        valid_blocks = blocks[80:]

        train_path = str(Path(tmpdir) / "train.bin")
        valid_path = str(Path(tmpdir) / "valid.bin")

        save_tokens_bin(np.concatenate(train_blocks), train_path, seq_len=block_size)
        save_tokens_bin(np.concatenate(valid_blocks), valid_path, seq_len=block_size)

        meta = {
            "block_size":    block_size,
            "train_blocks":  len(train_blocks),
            "valid_blocks":  len(valid_blocks),
            "train_tokens":  len(train_blocks) * block_size,
            "valid_tokens":  len(valid_blocks) * block_size,
        }
        with open(Path(tmpdir) / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        log.info(f"  train.bin: {len(train_blocks)} blocks × {block_size} tokens")
        log.info(f"  valid.bin: {len(valid_blocks)} blocks × {block_size} tokens")

        # 验证 PretrainDataset 能正确读取
        ds_train = PretrainDataset(train_path, block_size=block_size)
        ds_valid = PretrainDataset(valid_path, block_size=block_size)
        log.info(f"  [OK] PretrainDataset: train={len(ds_train)}, valid={len(ds_valid)}")

        x, y = ds_train[0]
        assert x.shape == (block_size,), f"x shape: {x.shape}"
        assert y.shape == (block_size,), f"y shape: {y.shape}"
        assert (y[:-1] == x[1:]).all(), "y 应是 x 的右移版本（next token prediction）"
        log.info(f"  [OK] 样本形状: x={x.shape}, y={y.shape}")

    print("\n[OK] 9-pretrain-data.py smoke test 通过\n")


def main():
    args = parse_args()
    log = setup_logging()

    if args.smoke:
        smoke_test(log)
        return

    # ── 正式处理 ──────────────────────────────────
    if not args.input:
        log.error("请提供 --input 数据路径，或使用 --smoke 做 smoke test")
        sys.exit(1)

    # 加载 tokenizer
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        log.info(f"tokenizer 加载成功: vocab_size={tokenizer.vocab_size}")
    except Exception as e:
        log.error(f"tokenizer 加载失败: {e}")
        log.error(f"请先运行 python 3-tokenizer.py 训练 tokenizer")
        sys.exit(1)

    # 处理数据
    max_samples = args.max_samples if args.max_samples > 0 else None
    stats = process_pretrain_data(
        input_paths=args.input,
        output_dir=args.output,
        tokenizer=tokenizer,
        block_size=args.block_size,
        valid_ratio=args.valid_ratio,
        max_samples=max_samples,
        text_field=args.text_field,
    )

    if stats:
        log.info("\n=== 处理统计 ===")
        for k, v in stats.items():
            log.info(f"  {k:25s}: {v:,}")
        log.info(f"\n输出目录: {args.output}")
        log.info(f"可用于 10-pretrain.py 训练")


if __name__ == "__main__":
    main()
