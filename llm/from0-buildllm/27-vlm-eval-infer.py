#!/usr/bin/env python3
"""
27-vlm-eval-infer.py — VLM 评估与单图推理
验收: python 27-vlm-eval-infer.py --smoke
      python 27-vlm-eval-infer.py --model_dir checkpoints/vlm_sft --image test.jpg --prompt "这是什么？"
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import tempfile
import time
import torch

from llm_from0.config import setup_logging, detect_device
from llm_from0.model_config import get_llm_config, VLMConfig
from llm_from0.transformer import LLM
from llm_from0.vision_encoder import VisionProjector
from llm_from0.vlm_model import VLM
from llm_from0.utils import json_dump

# 固定评估集（smoke 用随机回答验证流程）
FIXED_EVAL = [
    {"task": "caption",  "prompt": "请描述这张图片的主要内容。",       "image": None},
    {"task": "counting", "prompt": "图片中有几个物体？",               "image": None},
    {"task": "color",    "prompt": "图片中主要的颜色是什么？",         "image": None},
    {"task": "general",  "prompt": "这张图片在哪里拍摄的？",           "image": None},
]


class FakeVisionEncoder(torch.nn.Module):
    def __init__(self, h=768, n=49): super().__init__(); self._h=h; self._n=n
    def forward(self,x): return torch.randn(x.size(0),self._n,self._h,device=x.device)
    def get_hidden_size(self): return self._h
    def get_num_patches(self): return self._n
    def parameters(self): return iter([])
    def named_parameters(self): return iter([])


class MockTok:
    vocab_size=256; bos_token_id=1; eos_token_id=2
    def encode(self,text,add_special_tokens=True):
        ids=[ord(c)%256 for c in text[:200]]
        return [1]+ids+[2] if add_special_tokens else ids
    def decode(self,ids,skip_special_tokens=False):
        return "".join(chr(i) if 32<=i<127 else "" for i in ids if i not in (0,1,2))
    def convert_tokens_to_ids(self,t): return 0


def run_vlm_eval(vlm, tokenizer, device, eval_items, max_new_tokens=64):
    results = []
    vlm.eval()
    for item in eval_items:
        prompt = item["prompt"]
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        img_tok = getattr(vlm, "image_token_id", vlm.image_token_id)
        ids = [img_tok] + ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        pixels = torch.randn(1, 3, 224, 224, device=device)
        t0 = time.time()
        with torch.no_grad():
            gen = vlm.generate(inp, pixel_values=pixels,
                                max_new_tokens=max_new_tokens, eos_token_id=2)
        response = tokenizer.decode(gen[0, len(ids):].tolist(), skip_special_tokens=True)
        elapsed  = time.time() - t0
        results.append({
            "task":     item["task"],
            "prompt":   prompt,
            "response": response,
            "elapsed":  round(elapsed, 2),
        })
    return results


def parse_args():
    p = argparse.ArgumentParser(description="VLM 评估与推理")
    p.add_argument("--smoke",         action="store_true")
    p.add_argument("--profile",       default="tiny")
    p.add_argument("--model_dir",     default="", help="VLM 模型目录")
    p.add_argument("--tokenizer_dir", default="models/tokenizer")
    p.add_argument("--image",         default="", help="单张图片路径")
    p.add_argument("--prompt",        default="请描述这张图片。")
    p.add_argument("--output_dir",    default="outputs/vlm_eval")
    p.add_argument("--max_new_tokens",type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()
    log  = setup_logging()
    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.smoke:
        log.info(f"=== 27-vlm-eval-infer.py smoke [{args.profile}] ===")
        llm_cfg = get_llm_config(args.profile)
        vlm_cfg = VLMConfig(
            vision_hidden=768, num_raw_tokens=49, num_image_tokens=16,
            projector_type="mlp", freeze_llm=2,
        )
        llm = LLM(llm_cfg).to(device)
        proj = VisionProjector(768, llm_cfg.hidden_size, "mlp", 16, 49)
        enc  = FakeVisionEncoder(768, 49)
        img_tok = llm_cfg.vocab_size - 1
        vlm_cfg.image_token_id = img_tok
        vlm = VLM(llm, enc, proj, vlm_cfg, img_tok).to(device)
        tok = MockTok()

        results = run_vlm_eval(vlm, tok, device, FIXED_EVAL, max_new_tokens=5)
        log.info("─" * 40)
        for r in results:
            log.info(f"  [{r['task']}] Q: {r['prompt'][:25]}")
            log.info(f"          A: {r['response'][:40]} ({r['elapsed']}s)")

        with tempfile.TemporaryDirectory() as tmpdir:
            report = {
                "model":   "smoke_test",
                "results": results,
                "summary": {t: next(r for r in results if r["task"]==t) for t in
                             ["caption","counting","color","general"] if
                             any(r["task"]==t for r in results)}
            }
            json_dump(report, tmpdir + "/vlm_eval_report.json")
            log.info("[OK] 评估报告生成成功")

        print(f"\n[OK] 27-vlm-eval-infer.py smoke test 通过\n")
        return

    # 正式推理
    if args.model_dir:
        vlm = VLM.from_pretrained(args.model_dir, map_location=dev_str).to(device)
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        except Exception as e:
            log.error(f"tokenizer 加载失败: {e}"); sys.exit(1)

        if args.image:
            from PIL import Image
            img = Image.open(args.image).convert("RGB")
            # 使用 processor 预处理
            from llm_from0.vision_encoder import VisionEncoder
            pixels = vlm.vision_enc._processor(images=img, return_tensors="pt")["pixel_values"]
            ids = tok.encode(args.prompt, add_special_tokens=True)
            ids = [vlm.image_token_id] + ids
            inp = torch.tensor([ids], device=device)
            print(f"[Prompt] {args.prompt}")
            print("[Response] ", end="", flush=True)
            with torch.no_grad():
                gen = vlm.generate(inp, pixel_values=pixels.to(device),
                                    max_new_tokens=args.max_new_tokens, eos_token_id=tok.eos_token_id)
            response = tok.decode(gen[0, len(ids):], skip_special_tokens=True)
            print(response)
        else:
            # 跑固定评估集（需传真实图片，暂用随机）
            results = run_vlm_eval(vlm, tok, device, FIXED_EVAL, args.max_new_tokens)
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
            json_dump({"results": results}, str(Path(args.output_dir) / "vlm_eval_report.json"))


if __name__ == "__main__":
    main()
