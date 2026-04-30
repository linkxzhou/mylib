#!/usr/bin/env python3
"""
3-tokenizer.py — 从零训练 BPE Tokenizer

## 功能
  从原始文本语料训练 BPE tokenizer，并导出为 HuggingFace 兼容格式。
  包括：
  - 支持 jsonl/txt/parquet/csv 语料输入
  - 训练 BPE tokenizer（ByteLevel）
  - 添加项目专用特殊 token（<pad>/<unk>/<bos>/<eos>/<image> 等）
  - 导出为 HuggingFace PreTrainedTokenizerFast 格式
  - 评估压缩率、unk 比例、常见样本切分效果

## 使用方式
  # smoke test（用内置样本，无需真实数据）
  python 3-tokenizer.py --smoke

  # 从语料训练（jsonl 格式，每行含 "text" 字段）
  python 3-tokenizer.py --corpus datasets/pretrain/ --vocab_size 16000

  # 评估已有 tokenizer
  python 3-tokenizer.py --eval_only --tokenizer_dir models/tokenizer

## 核心逻辑
  llm_from0/tokenizer.py：train_bpe_tokenizer、evaluate_tokenizer、SPECIAL_TOKENS
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from llm_from0.config import setup_logging
from llm_from0.tokenizer import (
    SPECIAL_TOKENS, train_bpe_tokenizer, evaluate_tokenizer,
)
from llm_from0.utils import iter_file, iter_dir, clean_text


def parse_args():
    p = argparse.ArgumentParser(description="从零训练 BPE Tokenizer")
    p.add_argument("--smoke",       action="store_true", help="快速 smoke test（用内置样本）")
    p.add_argument("--corpus",      default="", help="语料目录或文件路径")
    p.add_argument("--text_field",  default="text", help="jsonl 中文本字段名，默认 'text'")
    p.add_argument("--vocab_size",  type=int, default=16000, help="词表大小，默认 16000")
    p.add_argument("--tokenizer_dir", default="models/tokenizer", help="tokenizer 保存/加载目录")
    p.add_argument("--eval_only",   action="store_true", help="只评估已有 tokenizer")
    p.add_argument("--max_samples", type=int, default=0, help="限制语料条数（0=不限制）")
    return p.parse_args()


SMOKE_CORPUS = [
    "人工智能是计算机科学的一个分支，它企图了解智能的实质，",
    "并生产出一种新的能以人类智能相似的方式做出反应的智能机器。",
    "PyTorch is an open source machine learning library based on the Torch library.",
    "def hello_world():\n    print('Hello, World!')\n    return 42",
    "数学公式：E=mc²，勾股定理：a²+b²=c²",
    "中英文混合：This is a test 这是一个测试，包含数字123和符号!@#",
    "《红楼梦》是中国古典文学的巅峰之作，作者曹雪芹。",
    "机器学习、深度学习、自然语言处理是AI的三大核心方向。",
] * 50  # 重复50次确保足够训练样本


def corpus_iter(corpus_path: str, text_field: str, max_samples: int):
    """从文件或目录中流式读取文本"""
    p = Path(corpus_path)
    if p.is_dir():
        reader = iter_dir(corpus_path)
    else:
        reader = iter_file(corpus_path)
    count = 0
    for rec in reader:
        if isinstance(rec, dict):
            text = rec.get(text_field, "") or rec.get("content", "") or ""
        else:
            text = str(rec)
        text = clean_text(text)
        if text:
            yield text
            count += 1
            if max_samples and count >= max_samples:
                break


def main():
    args = parse_args()
    log = setup_logging()

    tokenizer_dir = args.tokenizer_dir

    # ── eval_only 模式 ────────────────────────────
    if args.eval_only:
        log.info(f"评估模式：加载 {tokenizer_dir}")
        evaluate_tokenizer(tokenizer_dir)
        return

    # ── smoke test ────────────────────────────────
    if args.smoke:
        log.info("=== 3-tokenizer.py smoke test ===")
        log.info(f"使用内置样本（{len(SMOKE_CORPUS)} 条）训练 tiny tokenizer...")

        train_bpe_tokenizer(
            corpus_iter=iter(SMOKE_CORPUS),
            save_dir=tokenizer_dir,
            vocab_size=1000,  # smoke test 用小词表
        )
        log.info(f"Tokenizer 保存到: {tokenizer_dir}")

        # 验证可以用 AutoTokenizer 加载
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer_dir)
            samples = ["你好世界", "Hello PyTorch", "<image><im_start>user<im_end>"]
            for s in samples:
                ids = tok.encode(s)
                decoded = tok.decode(ids)
                log.info(f"  encode({repr(s)}) -> {ids[:8]}... -> {repr(decoded)}")
            # 验证特殊 token
            for sp in ["<pad>", "<bos>", "<eos>", "<image>"]:
                tid = tok.convert_tokens_to_ids(sp)
                log.info(f"  {sp:12s} -> id={tid}")
        except ImportError:
            log.warning("未安装 transformers，跳过 AutoTokenizer 验证")

        print("\n[OK] 3-tokenizer.py smoke test 通过\n")
        return

    # ── 正式训练 ──────────────────────────────────
    if not args.corpus:
        log.error("请提供 --corpus 语料路径，或使用 --smoke 做 smoke test")
        sys.exit(1)

    log.info(f"语料路径: {args.corpus}")
    log.info(f"词表大小: {args.vocab_size}")
    log.info(f"保存目录: {tokenizer_dir}")

    corpus = corpus_iter(args.corpus, args.text_field, args.max_samples)
    train_bpe_tokenizer(
        corpus_iter=corpus,
        save_dir=tokenizer_dir,
        vocab_size=args.vocab_size,
    )
    log.info(f"\nTokenizer 训练完成，保存到: {tokenizer_dir}")

    # 自动评估
    evaluate_tokenizer(tokenizer_dir)


if __name__ == "__main__":
    main()
