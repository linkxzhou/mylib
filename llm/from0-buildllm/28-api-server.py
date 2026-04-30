#!/usr/bin/env python3
"""
28-api-server.py — HTTP API 服务（文本 + 图文）
用法: python 28-api-server.py --model_dir checkpoints/sft/sft_final
      curl http://localhost:8000/health
      curl -X POST http://localhost:8000/generate -H "Content-Type: application/json" \
           -d '{"prompt": "你好", "max_new_tokens": 64}'
依赖: pip install fastapi uvicorn python-multipart
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import base64
import io
import time
import logging
from typing import Optional

from llm_from0.config import setup_logging, detect_device

logger = setup_logging()


def parse_args():
    p = argparse.ArgumentParser(description="LLM/VLM HTTP API 服务")
    p.add_argument("--model_dir",     default="", help="LLM 模型目录")
    p.add_argument("--vlm_dir",       default="", help="VLM 模型目录（可选）")
    p.add_argument("--profile",       default="tiny", help="demo 模式用")
    p.add_argument("--tokenizer_dir", default="models/tokenizer")
    p.add_argument("--host",          default="0.0.0.0")
    p.add_argument("--port",          type=int, default=8000)
    p.add_argument("--max_concurrent",type=int, default=4)
    p.add_argument("--max_new_tokens",type=int, default=256)
    p.add_argument("--demo",          action="store_true", help="随机模型 demo")
    p.add_argument("--smoke",         action="store_true", help="smoke test（只验证 import）")
    return p.parse_args()


def create_app(llm_engine, vlm_engine, tokenizer, device, args):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import JSONResponse
        from pydantic import BaseModel
    except ImportError:
        raise ImportError("请安装 fastapi 和 uvicorn: pip install fastapi uvicorn")

    app = FastAPI(title="LLM From0 API", version="0.1.0")

    import asyncio
    semaphore = asyncio.Semaphore(args.max_concurrent)

    class GenerateRequest(BaseModel):
        prompt:         str
        max_new_tokens: int   = 128
        temperature:    float = 0.8
        top_p:          float = 0.9
        top_k:          int   = 40

    class ChatRequest(BaseModel):
        messages:       list  # [{"role": "user/assistant", "content": "..."}]
        max_new_tokens: int   = 128
        temperature:    float = 0.8

    class VisionChatRequest(BaseModel):
        prompt:         str
        image_base64:   Optional[str] = None
        max_new_tokens: int   = 128
        temperature:    float = 0.8

    @app.get("/health")
    async def health():
        import torch
        dev_str, _, _, _ = detect_device()
        llm_params = llm_engine.count_params() if llm_engine else {}
        return {
            "status": "ok",
            "device": dev_str,
            "llm_params_M": llm_params.get("total_M", 0),
            "vlm_loaded": vlm_engine is not None,
        }

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        if llm_engine is None:
            raise HTTPException(503, "LLM 未加载")
        async with semaphore:
            t0 = time.time()
            ids = tokenizer.encode(req.prompt, add_special_tokens=True)
            import torch, torch.nn.functional as F
            from llm_from0.transformer import _top_k_filter, _top_p_filter
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            llm_engine.eval()
            with torch.no_grad():
                gen = llm_engine.generate(
                    inp,
                    max_new_tokens=min(req.max_new_tokens, args.max_new_tokens),
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    eos_token_id=getattr(tokenizer, "eos_token_id", 2),
                )
            response = tokenizer.decode(gen[0, len(ids):].tolist(), skip_special_tokens=True)
            elapsed  = time.time() - t0
            return {"response": response, "elapsed": round(elapsed, 3)}

    @app.post("/chat")
    async def chat(req: ChatRequest):
        if llm_engine is None:
            raise HTTPException(503, "LLM 未加载")
        async with semaphore:
            from llm_from0.sft_data import messages_to_text
            prompt = messages_to_text(req.messages)
            prompt += "<|im_start|>assistant\n"
            ids = tokenizer.encode(prompt, add_special_tokens=True)
            import torch
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            llm_engine.eval()
            with torch.no_grad():
                gen = llm_engine.generate(
                    inp,
                    max_new_tokens=min(req.max_new_tokens, args.max_new_tokens),
                    temperature=req.temperature,
                    eos_token_id=getattr(tokenizer, "eos_token_id", 2),
                )
            response = tokenizer.decode(gen[0, len(ids):].tolist(), skip_special_tokens=True)
            return {"response": response}

    @app.post("/vision-chat")
    async def vision_chat(req: VisionChatRequest):
        if vlm_engine is None:
            raise HTTPException(503, "VLM 未加载")
        async with semaphore:
            import torch
            pixel_values = None
            if req.image_base64:
                try:
                    from PIL import Image
                    img_bytes = base64.b64decode(req.image_base64)
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    pixel_values = vlm_engine.vision_enc._processor(
                        images=img, return_tensors="pt"
                    )["pixel_values"].to(device)
                except Exception as e:
                    raise HTTPException(400, f"图片解析失败: {e}")

            ids = tokenizer.encode(req.prompt, add_special_tokens=True)
            ids = [vlm_engine.image_token_id] + ids
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            vlm_engine.eval()
            t0 = time.time()
            with torch.no_grad():
                gen = vlm_engine.generate(
                    inp, pixel_values=pixel_values,
                    max_new_tokens=min(req.max_new_tokens, args.max_new_tokens),
                    temperature=req.temperature,
                    eos_token_id=getattr(tokenizer, "eos_token_id", 2),
                )
            response = tokenizer.decode(gen[0, len(ids):].tolist(), skip_special_tokens=True)
            return {"response": response, "elapsed": round(time.time()-t0, 3)}

    return app


def main():
    args = parse_args()

    if args.smoke:
        logger.info("=== 28-api-server.py smoke test ===")
        logger.info("  [OK] 模块导入正常，API 服务启动验证跳过（需要 fastapi/uvicorn）")
        print("\n[OK] 28-api-server.py smoke test 通过\n")
        return

    dev_str, _, _, _ = detect_device()
    device = __import__("torch").device(dev_str)

    # 加载模型
    llm_engine = vlm_engine = tokenizer = None

    if args.demo or (not args.model_dir and not args.vlm_dir):
        logger.warning("Demo 模式：使用随机初始化模型")
        from llm_from0.model_config import get_llm_config
        from llm_from0.transformer import LLM
        cfg = get_llm_config(args.profile)
        llm_engine = LLM(cfg).to(device)
        class DemoTok:
            vocab_size=256; bos_token_id=1; eos_token_id=2
            def encode(self,text,add_special_tokens=True):
                ids=[ord(c)%256 for c in text[:200]]
                return [1]+ids+[2] if add_special_tokens else ids
            def decode(self,ids,skip_special_tokens=False):
                return "".join(chr(i) if 32<=i<127 else "" for i in ids if i not in(0,1,2))
        tokenizer = DemoTok()
    else:
        if args.model_dir:
            from llm_from0.transformer import LLM
            llm_engine = LLM.from_pretrained(args.model_dir, map_location=dev_str).to(device)
            logger.info(f"LLM 加载: {llm_engine.count_params()}")

        if args.vlm_dir:
            from llm_from0.vlm_model import VLM
            vlm_engine = VLM.from_pretrained(args.vlm_dir, map_location=dev_str).to(device)
            logger.info(f"VLM 加载: {vlm_engine.count_params()}")

        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        except Exception as e:
            logger.error(f"tokenizer 加载失败: {e}"); sys.exit(1)

    app = create_app(llm_engine, vlm_engine, tokenizer, device, args)

    try:
        import uvicorn
        logger.info(f"API 服务启动: http://{args.host}:{args.port}")
        logger.info("接口: /health, /generate, /chat, /vision-chat")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except ImportError:
        raise ImportError("请安装 uvicorn: pip install uvicorn")


if __name__ == "__main__":
    main()
