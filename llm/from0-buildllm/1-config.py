#!/usr/bin/env python3
"""
1-config.py — 全局配置与设备适配

## 功能
  展示并验证全局配置系统，包括：
  - 三档 LLM 配置（tiny / small-60m / small-100m）
  - VLM 配置模板
  - 设备自动检测与推荐参数
  - 目录结构初始化
  - 配置快照导出

## 使用方式
  python 1-config.py --profile tiny
  python 1-config.py --profile small-100m --save_snapshot
  python 1-config.py --smoke

## 核心逻辑
  llm_from0/config.py：setup_logging、detect_device、LLMConfig、VLMConfig、PROFILES
"""
import sys
import json
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from llm_from0.config import (
    setup_logging, detect_device,
    LLMConfig, VLMConfig, PROFILES,
    build_config, save_config_snapshot,
)


def parse_args():
    p = argparse.ArgumentParser(description="全局配置与设备适配")
    p.add_argument("--profile", default="tiny",
                   choices=list(PROFILES.keys()),
                   help="配置档位：tiny / small-60m / small-100m")
    p.add_argument("--smoke", action="store_true",
                   help="快速 smoke test（不输出文件）")
    p.add_argument("--save_snapshot", action="store_true",
                   help="将配置快照保存到 outputs/config_snapshot.json")
    return p.parse_args()


def main():
    args = parse_args()
    log = setup_logging()

    # ── 构建完整配置 ──────────────────────────────
    cfg = build_config(args.profile)

    log.info(f"\n=== 配置档位: [{args.profile}] ===")
    log.info(f"  device={cfg['device']}, dtype={cfg['dtype']}")
    log.info(f"  recommended_batch_size={cfg['recommended_batch_size']}, "
             f"num_workers={cfg['num_workers']}")

    # ── LLM 配置详情 ──────────────────────────────
    llm = cfg["llm"]
    log.info(f"\n=== LLM 配置 ===")
    log.info(f"  vocab_size={llm['vocab_size']}, hidden_size={llm['hidden_size']}")
    log.info(f"  num_layers={llm['num_layers']}, num_heads={llm['num_heads']}, "
             f"num_kv_heads={llm['num_kv_heads']}")
    log.info(f"  intermediate_size={llm['intermediate_size']}, max_seq_len={llm['max_seq_len']}")
    log.info(f"  use_moe={llm['use_moe']}, tie_word_embeddings={llm['tie_word_embeddings']}")

    # ── 参数量估算 ────────────────────────────────
    pe = cfg["param_estimate"]
    log.info(f"\n=== 参数量估算 ===")
    for k, v in pe.items():
        log.info(f"  {k:20s}: {v:.3f} M")

    # ── VLM 配置 ──────────────────────────────────
    vlm = cfg["vlm"]
    log.info(f"\n=== VLM 配置（默认值）===")
    log.info(f"  vision_encoder={vlm['vision_encoder']}, image_size={vlm['image_size']}")
    log.info(f"  num_image_tokens={vlm['num_image_tokens']}, vision_hidden={vlm['vision_hidden']}")
    log.info(f"  projector_type={vlm['projector_type']}")
    log.info(f"  freeze_vision={vlm['freeze_vision']}, freeze_llm={vlm['freeze_llm']}")

    # ── 目录结构 ──────────────────────────────────
    paths = cfg["paths"]
    log.info(f"\n=== 目录结构 ===")
    for name, path in paths.items():
        if isinstance(path, str) and path != ".":
            Path(path).mkdir(parents=True, exist_ok=True)
            log.info(f"  {name:20s}: {path}")

    # ── 配置快照 ──────────────────────────────────
    if args.save_snapshot and not args.smoke:
        out_path = str(Path(paths.get("outputs_dir", "outputs")) / "config_snapshot.json")
        save_config_snapshot(cfg, out_path)
        log.info(f"\n配置快照已保存到: {out_path}")

    if args.smoke:
        print("\n[OK] 1-config.py smoke test 通过\n")


if __name__ == "__main__":
    main()
