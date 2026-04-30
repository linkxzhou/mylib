#!/usr/bin/env python3
"""
2-utils.py — 通用工具与数据基础能力

## 功能
  展示并验证 llm_from0/utils.py 中的核心工具函数，包括：
  - 文件流式读取（jsonl/json/txt/parquet/csv）
  - 中文文本清洗（去控制字符、规范空白、去重复标点）
  - SHA1 精确去重
  - .bin token 文件读写
  - 随机种子、目录创建、JSON 工具

## 使用方式
  python 2-utils.py --smoke
  python 2-utils.py --demo_file path/to/data.jsonl

## 核心逻辑
  llm_from0/utils.py：set_seed、iter_file、clean_text、dedup_texts、
                       save/load_tokens_bin、json_dump/json_load
"""
import sys
import argparse
import tempfile
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from llm_from0.config import setup_logging
from llm_from0.utils import (
    set_seed, safe_mkdir, count_file_lines,
    clean_text, dedup_texts,
    save_tokens_bin, load_tokens_bin,
    json_dump, json_load,
    iter_file,
)


def parse_args():
    p = argparse.ArgumentParser(description="通用工具与数据基础能力")
    p.add_argument("--smoke", action="store_true", help="快速 smoke test")
    p.add_argument("--demo_file", default="", help="演示文件路径（jsonl/txt/csv/parquet）")
    return p.parse_args()


def smoke_test(log):
    """用内置样本跑通所有工具函数"""
    log.info("=== 2-utils.py smoke test ===")

    # 1. 随机种子
    set_seed(42)
    log.info("[OK] set_seed(42)")

    # 2. 目录创建
    safe_mkdir("outputs", "logs")
    log.info("[OK] safe_mkdir")

    # 3. 文本清洗
    raw_texts = [
        "  你好，，世界！！  ",
        "Hello\x00World\t测试\n",
        "  重复  重复  空白  ",
        "这是正常的中文句子。",
        "",  # 空文本，将被过滤
    ]
    cleaned = [clean_text(t) for t in raw_texts]
    for orig, cln in zip(raw_texts, cleaned):
        log.info(f"  原始: {repr(orig)}")
        log.info(f"  清洗: {repr(cln)}")
    log.info("[OK] clean_text")

    # 4. 去重
    texts = ["你好世界", "Hello World", "你好世界", "PyTorch", "Hello World", "新内容"]
    unique = list(dedup_texts(texts))
    assert len(unique) == 4, f"去重后应有4条，实际: {len(unique)}"
    log.info(f"[OK] dedup_texts: {len(texts)} -> {len(unique)} 条")

    # 5. .bin 文件保存与读取
    import numpy as np
    tokens = [np.array([1, 2, 3, 100, 200], dtype=np.uint16),
              np.array([42, 43, 44], dtype=np.uint16)]
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = str(Path(tmpdir) / "test.bin")
        all_tokens = np.concatenate(tokens)
        save_tokens_bin(all_tokens, bin_path)
        loaded, seq_len = load_tokens_bin(bin_path)
        assert np.array_equal(loaded, all_tokens), "bin 读写不一致"
        log.info(f"[OK] save/load_tokens_bin: {len(loaded)} tokens, seq_len={seq_len}")

    # 6. JSON 工具
    with tempfile.TemporaryDirectory() as tmpdir:
        jpath = str(Path(tmpdir) / "sub" / "test.json")
        data = {"name": "test", "value": 42, "中文": "测试"}
        json_dump(data, jpath)
        loaded_json = json_load(jpath)
        assert loaded_json == data, "JSON 读写不一致"
        log.info("[OK] json_dump / json_load")

    # 7. iter_file（从内存样本）
    sample_jsonl = [
        '{"text": "第一条", "label": 0}',
        '{"text": "第二条", "label": 1}',
        '{"text": "第三条", "label": 2}',
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        f.write("\n".join(sample_jsonl))
        tmp_path = f.name
    records = list(iter_file(tmp_path))
    assert len(records) == 3
    assert records[0]["text"] == "第一条"
    log.info(f"[OK] iter_file (jsonl): 读取 {len(records)} 条")
    Path(tmp_path).unlink()

    print("\n[OK] 2-utils.py smoke test 通过\n")


def demo_file(path: str, log):
    """演示读取真实文件"""
    log.info(f"\n=== 读取文件: {path} ===")
    records = []
    for i, rec in enumerate(iter_file(path)):
        records.append(rec)
        if i < 5:
            log.info(f"  [{i}] {str(rec)[:100]}")
        if i >= 99:
            log.info("  ... (只展示前100条)")
            break
    log.info(f"共读取 {len(records)} 条样本")

    # 文本清洗演示（假设每条有 text 字段或是字符串）
    texts = []
    for r in records[:20]:
        if isinstance(r, dict):
            t = r.get("text") or r.get("content") or str(r)
        else:
            t = str(r)
        texts.append(t)

    cleaned = [clean_text(t) for t in texts]
    unique = list(dedup_texts(cleaned))
    log.info(f"清洗并去重前20条: {len(texts)} -> {len(unique)} 条")


def main():
    args = parse_args()
    log = setup_logging()

    if args.smoke or not args.demo_file:
        smoke_test(log)
    else:
        demo_file(args.demo_file, log)


if __name__ == "__main__":
    main()
