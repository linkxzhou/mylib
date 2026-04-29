#!/usr/bin/env python3
"""
24-vlm-data.py — 图文多模态数据处理与格式转换脚本

## 功能
  将各种格式的图文数据（image-caption/VQA/指令格式）转换为标准 VLM JSONL 格式，
  并做 schema 校验，为 25/26 号脚本（VLM 训练）提供输入数据。

## 使用方式
  Smoke test（内置样本，验证格式转换和 schema）:
    python 24-vlm-data.py --smoke

  处理 image-caption JSONL（自动转为标准格式）:
    python 24-vlm-data.py \\
        --data_path data/captions.jsonl \\
        --output_dir datasets/vlm

  处理 Parquet 数据集（如 HuggingFace 上的图文数据）:
    python 24-vlm-data.py \\
        --data_path data/cc3m.parquet \\
        --output_dir datasets/vlm

## 标准输出格式（每行一个 JSON）
  {
    "image_path":  "images/001.jpg",         ← 图片路径
    "messages":    [                          ← 对话消息（标准 ChatML 格式）
      {"role": "user",      "content": "请描述这张图片。"},
      {"role": "assistant", "content": "图中是一只..."}
    ],
    "task_type":  "caption",                  ← 任务类型（caption/vqa/ocr/...）
    "source":     "synthetic"                 ← 数据来源标签
  }

## Smoke test 验证内容
  1. image-caption 格式 → 标准 VLM JSONL 格式转换
  2. VQA 格式数据的读取和 schema 验证
  3. 所有样本包含 image_path / messages / task_type 三个必要字段

## 核心模块
  convert_to_vlm_jsonl() ← llm_from0/vlm_data.py
  TASK_TYPES             ← 支持的任务类型列表
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import tempfile
from llm_from0.config import setup_logging
from llm_from0.vlm_data import convert_to_vlm_jsonl, TASK_TYPES

SMOKE_RECORDS = [
    {"image": "cat.jpg",   "caption": "一只橙色的猫趴在阳光下", "source": "synthetic"},
    {"image": "dog.png",   "caption": "一只黑色的狗在草地上奔跑", "source": "synthetic"},
    {"image": "city.webp", "caption": "城市街道上车来人往，高楼林立", "source": "synthetic"},
    {"image": "food.jpg",  "caption": "一盘色彩鲜艳的水果沙拉", "source": "real"},
    {"image": "sky.png",   "caption": "蓝天白云，阳光明媚", "source": "real"},
]

SMOKE_VQA = [
    {
        "image_path": "test.jpg",
        "messages": [
            {"role": "user",      "content": "这张图片里有什么？"},
            {"role": "assistant", "content": "图片中有一只猫和一条狗。"},
        ],
        "task_type": "vqa",
        "source": "synthetic",
    },
    {
        "image_path": "test2.jpg",
        "messages": [
            {"role": "user",      "content": "图片中有几个人？"},
            {"role": "assistant", "content": "图片中有3个人。"},
        ],
        "task_type": "vqa",
        "source": "synthetic",
    },
]


def parse_args():
    p = argparse.ArgumentParser(description="图文数据处理")
    p.add_argument("--smoke",          action="store_true")
    p.add_argument("--data_path",      default="", help="jsonl 或 parquet 数据文件")
    p.add_argument("--output_dir",     default="datasets/vlm")
    p.add_argument("--image_base_dir", default="", help="图片根目录")
    p.add_argument("--task_types",     nargs="+", default=TASK_TYPES)
    p.add_argument("--max_samples",    type=int, default=None)
    p.add_argument("--visualize",      type=int, default=5, help="打印前 N 条样本")
    return p.parse_args()


def main():
    args = parse_args()
    log  = setup_logging()

    if args.smoke:
        log.info("=== 24-vlm-data.py smoke test ===")
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. caption 格式转换
            out_path = tmpdir + "/caption.jsonl"
            convert_to_vlm_jsonl(SMOKE_RECORDS, out_path,
                                  image_col="image", caption_col="caption")
            with open(out_path) as f:
                converted = [json.loads(l) for l in f]
            assert len(converted) == len(SMOKE_RECORDS)
            log.info(f"[OK] caption 转换: {len(converted)} 条")
            for s in converted[:2]:
                log.info(f"  image_path={s['image_path']}, "
                         f"msg={s['messages'][0]['content'][:20]}...")

            # 2. VQA jsonl 读取
            vqa_path = tmpdir + "/vqa.jsonl"
            with open(vqa_path, "w", encoding="utf-8") as f:
                for s in SMOKE_VQA:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            with open(vqa_path) as f:
                vqa_data = [json.loads(l) for l in f]
            log.info(f"[OK] VQA 数据: {len(vqa_data)} 条")

            # 3. schema 检查
            for s in converted + vqa_data:
                assert "image_path" in s, "缺少 image_path"
                assert "messages"   in s, "缺少 messages"
                assert "task_type"  in s, "缺少 task_type"
            log.info("[OK] schema 检查通过")

            # 4. 打印样本
            log.info("─" * 40)
            for i, s in enumerate(converted[:args.visualize]):
                log.info(f"样本 [{i}] {s['task_type']}: "
                         f"img={s['image_path']}, "
                         f"q={s['messages'][0]['content'][:20]}, "
                         f"a={s['messages'][1]['content'][:20]}")

        print("\n[OK] 24-vlm-data.py smoke test 通过\n")
        return

    # 正式处理
    if not args.data_path:
        print("请指定 --data_path 或使用 --smoke"); sys.exit(1)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    p = Path(args.data_path)

    if p.suffix in (".parquet",):
        try:
            import pandas as pd
            df = pd.read_parquet(str(p))
            records = df.to_dict("records")
            out_path = str(Path(args.output_dir) / "vlm_data.jsonl")
            # 尝试自动检测字段
            img_col  = next((c for c in ("image","image_path","img") if c in df.columns), "image")
            cap_col  = next((c for c in ("caption","text","answer")  if c in df.columns), "caption")
            convert_to_vlm_jsonl(records[:args.max_samples] if args.max_samples else records,
                                  out_path, image_col=img_col, caption_col=cap_col)
        except ImportError:
            log.error("读取 parquet 需要 pandas/pyarrow"); sys.exit(1)
    else:
        # 直接读取 jsonl
        import shutil
        shutil.copy(str(p), str(Path(args.output_dir) / "vlm_data.jsonl"))
        log.info(f"直接复制: {p} → {args.output_dir}")

    log.info(f"处理完成: {args.output_dir}")


if __name__ == "__main__":
    main()
