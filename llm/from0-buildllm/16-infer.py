#!/usr/bin/env python3
"""
16-infer.py — LLM 命令行推理入口脚本（支持流式输出和交互模式）

## 功能
  加载训练好的 LLM，进行文本生成推理，支持：
  1. 单条 Prompt 推理（--prompt）
  2. 流式逐 token 输出（实时显示生成过程）
  3. 多轮交互命令行聊天（--interactive，支持对话历史）

## 使用方式
  Smoke test:
    python 16-infer.py --smoke

  单条推理（流式输出）:
    python 16-infer.py \\
        --model_dir   checkpoints/sft/sft_final \\
        --tokenizer_dir models/tokenizer \\
        --prompt      "请解释 Transformer 的注意力机制" \\
        --max_new_tokens 256 \\
        --temperature  0.8

  交互模式（多轮对话）:
    python 16-infer.py \\
        --model_dir checkpoints/sft/sft_final \\
        --interactive

  关闭流式输出（等待生成完再显示）:
    python 16-infer.py ... --no_stream

## 采样参数
  --temperature:  采样温度（< 1 更保守，> 1 更随机，0.7~0.9 通常效果好）
  --top_k:        Top-k 过滤（通常 40~100）
  --top_p:        Nucleus 采样（通常 0.85~0.95）
  --rep_penalty:  重复惩罚（> 1 减少重复，通常 1.1~1.3）

## 技术特点
  - 使用 KV Cache 加速增量推理（首 token 全量，后续增量）
  - 实现流式输出（逐 token 解码并打印）
  - 交互模式保留最近 3 轮（6 条）历史（超长历史截断保留）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import time
import torch

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config
from llm_from0.transformer import LLM


def stream_generate(
    model,
    tokenizer,
    prompt:         str,
    device,
    max_new_tokens: int   = 128,
    temperature:    float = 0.8,
    top_k:          int   = 40,
    top_p:          float = 0.9,
    rep_penalty:    float = 1.1,
    eos_token_id    = None,
    stream:         bool  = True,
):
    """
    流式自回归文本生成（带 KV Cache）。

    与 LLM.generate() 的区别：
      - 此函数支持逐 token 流式打印（实时显示生成）
      - 使用 KV Cache（首次全量，后续每步只传最新 1 个 token）
      - 适合交互式命令行使用

    参数:
        model:          LLM 模型（已移到 device）
        tokenizer:      tokenizer（用于 encode/decode）
        prompt:         输入文本
        device:         计算设备
        max_new_tokens: 最多生成 token 数
        temperature:    采样温度
        top_k:          Top-k 过滤
        top_p:          Nucleus 采样
        rep_penalty:    重复惩罚系数
        eos_token_id:   终止 token id（None = 不提前停止）
        stream:         是否逐 token 实时打印

    返回:
        (decoded_text: str, elapsed_seconds: float)
    """
    import torch.nn.functional as F
    from llm_from0.transformer import _top_k_filter, _top_p_filter, _apply_rep_penalty

    ids     = tokenizer.encode(prompt, add_special_tokens=True)
    inp     = torch.tensor([ids], dtype=torch.long, device=device)
    generated = inp.clone()
    t0 = time.time()
    new_tokens = []

    model.eval()
    past_kvs = None

    with torch.no_grad():
        for _ in range(max_new_tokens):
            cur_inp = generated if past_kvs is None else generated[:, -1:]
            out     = model(cur_inp, past_kvs=past_kvs, use_cache=True)
            past_kvs = out["past_kvs"]
            logits   = out["logits"][:, -1, :]

            if rep_penalty != 1.0:
                logits = _apply_rep_penalty(logits, generated, rep_penalty)
            if temperature != 1.0:
                logits = logits / temperature
            if top_k > 0:
                logits = _top_k_filter(logits, top_k)
            if top_p < 1.0:
                logits = _top_p_filter(logits, top_p)

            probs  = F.softmax(logits, dim=-1)
            next_t = torch.multinomial(probs, 1)
            generated = torch.cat([generated, next_t], dim=1)
            tok_id = next_t[0, 0].item()
            new_tokens.append(tok_id)

            if stream:
                tok_str = tokenizer.decode([tok_id], skip_special_tokens=True)
                print(tok_str, end="", flush=True)

            if eos_token_id is not None and tok_id == eos_token_id:
                break

    if stream:
        print()  # newline
    elapsed = time.time() - t0
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return decoded, elapsed


def parse_args():
    p = argparse.ArgumentParser(description="LLM 推理")
    p.add_argument("--smoke",         action="store_true")
    p.add_argument("--model_dir",     default="", help="模型目录")
    p.add_argument("--profile",       default="tiny", help="smoke 时使用")
    p.add_argument("--tokenizer_dir", default="models/tokenizer")
    p.add_argument("--prompt",        default="你好，")
    p.add_argument("--max_new_tokens",type=int,   default=128)
    p.add_argument("--temperature",   type=float, default=0.8)
    p.add_argument("--top_k",         type=int,   default=40)
    p.add_argument("--top_p",         type=float, default=0.9)
    p.add_argument("--rep_penalty",   type=float, default=1.1)
    p.add_argument("--interactive",   action="store_true", help="进入命令行聊天")
    p.add_argument("--no_stream",     action="store_true", help="关闭流式输出")
    return p.parse_args()


class MockTok:
    vocab_size=256; bos_token_id=1; eos_token_id=2
    def encode(self, text, add_special_tokens=True):
        ids = [ord(c)%256 for c in text[:200]]
        return [1]+ids+[2] if add_special_tokens else ids
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) if 32<=i<127 else "·" for i in ids if i not in (0,1,2))


def main():
    args = parse_args()
    log  = setup_logging()
    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info(f"=== 16-infer.py smoke [{args.profile}] ===")
        cfg   = get_llm_config(args.profile)
        model = LLM(cfg).to(device)
        tok   = MockTok()

        out, elapsed = stream_generate(
            model, tok, "Hello World",
            device=device, max_new_tokens=10, stream=False,
        )
        log.info(f"[OK] 生成: '{out}' ({elapsed:.2f}s)")
        print(f"\n[OK] 16-infer.py smoke test 通过\n")
        return

    # 正式推理
    if not args.model_dir:
        print("请指定 --model_dir 或使用 --smoke")
        sys.exit(1)

    model = LLM.from_pretrained(args.model_dir, map_location=dev_str).to(device)
    params = model.count_params()
    log.info(f"模型加载: {args.model_dir} | 参数: {params['total_M']:.2f}M | 设备: {device}")

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    except Exception as e:
        log.error(f"tokenizer 加载失败: {e}"); sys.exit(1)

    eos = tok.eos_token_id

    if args.interactive:
        print("=== 交互模式（输入 quit 退出）===")
        history = []
        while True:
            user_input = input("\n[用户]: ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input:
                continue
            # 构建带历史的 prompt
            history.append(f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n")
            prompt = "".join(history[-6:])  # 保留最近 3 轮
            print("[助手]: ", end="", flush=True)
            response, elapsed = stream_generate(
                model, tok, prompt, device=device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=args.top_k,
                top_p=args.top_p, rep_penalty=args.rep_penalty,
                eos_token_id=eos, stream=not args.no_stream,
            )
            if args.no_stream:
                print(response)
            history.append(f"{response}<|im_end|>\n")
            print(f"  [{elapsed:.2f}s]")
    else:
        print(f"[Prompt]: {args.prompt}")
        print("[Response]: ", end="" if not args.no_stream else "\n", flush=True)
        response, elapsed = stream_generate(
            model, tok, args.prompt, device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k,
            top_p=args.top_p, rep_penalty=args.rep_penalty,
            eos_token_id=eos, stream=not args.no_stream,
        )
        if args.no_stream:
            print(response)
        print(f"\n[用时: {elapsed:.2f}s]")


if __name__ == "__main__":
    main()
