#!/usr/bin/env python3
"""
11-sft-data.py — SFT（监督微调）数据处理入口脚本

## 功能
  将原始对话数据（多种格式）处理为 SFT 训练用的 JSONL 文件，
  并验证 label masking（只训练 assistant 回答部分）是否正确。

## 使用方式
  Smoke test（内置样本，验证格式转换和 label mask）:
    python 11-sft-data.py --smoke

  正式处理:
    python 11-sft-data.py \\
        --input_paths  data/alpaca.jsonl data/sharegpt/ \\
        --tokenizer_dir models/tokenizer \\
        --output_dir   datasets/sft \\
        --max_len      2048 \\
        --valid_ratio  0.02

## 输出文件
  datasets/sft/
    sft_train.jsonl   ← 训练集（ChatML 格式 messages）
    sft_valid.jsonl   ← 验证集
    sft_meta.json     ← 样本数统计

## 支持的输入格式
  - Alpaca 格式：{"instruction": "...", "input": "...", "output": "..."}
  - ShareGPT 格式：{"conversations": [{"from": "human", ...}, ...]}
  - 标准格式：{"messages": [{"role": "user", ...}, ...]}
  以上格式自动识别并统一转换。

## 核心模块
  llm_from0/sft_data.py:
    normalize_sample()       ← 格式统一转换
    filter_sft_sample()      ← 质量过滤
    messages_to_text()       ← 转 ChatML 字符串
    build_labels_with_mask() ← 构建 label mask（非 assistant 位置 = -100）
    process_sft_data()       ← 完整 pipeline
    SFTDataset               ← PyTorch Dataset
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import tempfile
from llm_from0.config import setup_logging
from llm_from0.sft_data import (
    normalize_sample, filter_sft_sample, messages_to_text,
    build_labels_with_mask, process_sft_data, SFTDataset, sft_collate_fn,
)

# ── smoke test 内置样本 ──────────────────────────────────────────
# Alpaca 格式（instruction + input + output）：5 条中文示例
# 用于验证格式转换、质量过滤和 label mask 的正确性
SMOKE_ALPACA = [
    {"instruction": "解释什么是机器学习。", "input": "",
     "output": "机器学习是人工智能的一个子领域，通过让计算机从数据中自动学习规律和模式，而无需显式编程。"},
    {"instruction": "写一首关于春天的小诗。", "input": "",
     "output": "春风送暖入屠苏，梅花点点傲霜雪。柳绿桃红映碧水，莺歌燕舞报春归。"},
    {"instruction": "用 Python 实现斐波那契数列。", "input": "",
     "output": "def fib(n):\n    if n <= 1: return n\n    return fib(n-1) + fib(n-2)"},
    {"instruction": "翻译成英文。", "input": "今天天气真好。",
     "output": "The weather is really nice today."},
    {"instruction": "计算 15 × 17 等于多少。", "input": "",
     "output": "15 × 17 = 255。计算过程：15 × 17 = 15 × 10 + 15 × 7 = 150 + 105 = 255"},
]

# ShareGPT 格式（多轮对话 conversations 列表）：1 条示例
# 用于验证 ShareGPT → 标准 messages 格式的转换
SMOKE_SHAREGPT = [
    {"conversations": [
        {"from": "human", "value": "Transformer 的核心机制是什么？"},
        {"from": "gpt",   "value": "Transformer 的核心是自注意力（Self-Attention）机制，它允许模型在处理每个位置时，动态地关注输入序列中所有其他位置的信息，从而捕捉长距离依赖关系。"},
    ]},
]


class MockTokenizer:
    """
    smoke test 用的最简 tokenizer（字符级 ASCII 编码，无需安装 transformers）。
    convert_tokens_to_ids() 返回 0 表示不使用 <image> token（纯文本 SFT）。
    """
    def __init__(self, vocab_size: int = 256):
        self.vocab_size   = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True):
        # 字符级 ASCII 编码，取前 512 个字符
        ids = [ord(c) % self.vocab_size for c in text[:512]]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def convert_tokens_to_ids(self, token: str):
        return 0  # 无 <image> token，返回 0 = 不插入


def parse_args():
    p = argparse.ArgumentParser(description="SFT 数据处理")
    p.add_argument("--smoke",         action="store_true")
    p.add_argument("--input_paths",   nargs="+", default=[])
    p.add_argument("--tokenizer_dir", default="models/tokenizer")
    p.add_argument("--output_dir",    default="datasets/sft")
    p.add_argument("--max_len",       type=int, default=2048)
    p.add_argument("--max_samples",   type=int, default=None)
    p.add_argument("--valid_ratio",   type=float, default=0.02)
    return p.parse_args()


def main():
    args = parse_args()
    log = setup_logging()

    if args.smoke:
        log.info("=== 11-sft-data.py smoke test ===")
        tok = MockTokenizer()

        # 1. 格式转换
        for s in SMOKE_ALPACA:
            n = normalize_sample(s)
            assert n is not None
            assert filter_sft_sample(n)
            text = messages_to_text(n["messages"])
            ids  = tok.encode(text)
            labels = build_labels_with_mask(ids, tok, n["messages"])
            # 统计 label 中非 -100 的比例
            non_ignore = sum(1 for l in labels if l != -100)
            ratio = non_ignore / max(len(labels), 1)
            log.info(f"样本: {s['instruction'][:20]}... | label非-100: {non_ignore}/{len(labels)} ({ratio:.2%})")

        for s in SMOKE_SHAREGPT:
            n = normalize_sample(s)
            assert n is not None
            log.info(f"[OK] ShareGPT 格式转换: {n['messages'][0]['content'][:30]}...")

        # 2. 流程测试
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = tmpdir + "/smoke.jsonl"
            with open(data_path, "w", encoding="utf-8") as f:
                for s in SMOKE_ALPACA:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
                for s in SMOKE_SHAREGPT:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")

            meta = process_sft_data(
                input_paths = [data_path],
                output_dir  = tmpdir + "/out",
                tokenizer   = tok,
                max_len     = 512,
                valid_ratio = 0.2,
            )
            log.info(f"SFT 数据处理结果: {meta}")

            # Dataset 测试
            ds = SFTDataset(tmpdir + "/out/sft_train.jsonl", tok, max_len=512)
            log.info(f"SFTDataset: {len(ds)} 样本")
            if len(ds) > 0:
                sample = ds[0]
                log.info(f"  input_ids: {sample['input_ids'].shape}, "
                         f"labels: {sample['labels'].shape}")
                log.info(f"  label非-100比例: {(sample['labels']!=-100).float().mean():.2%}")

        print("\n[OK] 11-sft-data.py smoke test 通过\n")
        return

    if not args.input_paths:
        print("请指定 --input_paths 或使用 --smoke")
        sys.exit(1)

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    except Exception as e:
        log.error(f"tokenizer 加载失败: {e}")
        sys.exit(1)

    meta = process_sft_data(
        input_paths = args.input_paths,
        output_dir  = args.output_dir,
        tokenizer   = tok,
        max_len     = args.max_len,
        valid_ratio = args.valid_ratio,
        max_samples = args.max_samples,
    )
    log.info(f"完成: {meta}")


if __name__ == "__main__":
    main()
