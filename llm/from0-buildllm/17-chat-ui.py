#!/usr/bin/env python3
"""
17-chat-ui.py — Gradio 图形化文本聊天界面

## 功能
  基于 Gradio 构建 LLM 网页聊天界面，支持：
  - 多轮对话（保留历史，自动截断超长历史）
  - 实时参数调整（温度 / Top-p / 最大生成长度）
  - Demo 模式（随机初始化模型，无需真实训练好的模型，用于界面调试）

## 使用方式
  正式模式（需要训练好的模型）:
    python 17-chat-ui.py \\
        --model_dir     checkpoints/sft/sft_final \\
        --tokenizer_dir models/tokenizer \\
        --port          7860

  Demo 模式（随机初始化，界面展示）:
    python 17-chat-ui.py --demo

  启动后访问: http://localhost:7860

## 依赖
  pip install gradio

## 技术实现
  ChatEngine：
    - 管理对话历史（最近 max_history 轮）
    - 将历史格式化为 ChatML 格式 prompt
    - 使用 KV Cache 进行增量推理（与 16-infer.py 相同的 stream_generate 逻辑）
  Gradio UI（build_ui）：
    - Chatbot：消息历史展示（messages 格式）
    - Textbox：用户输入
    - Accordion：可折叠的生成参数控制面板
    - Slider：温度/Top-p/最大长度实时调整（无需重启）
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
from llm_from0.transformer import _top_k_filter, _top_p_filter, _apply_rep_penalty


def parse_args():
    p = argparse.ArgumentParser(description="Gradio 文本聊天界面")
    p.add_argument("--model_dir",     default="", help="模型目录")
    p.add_argument("--profile",       default="tiny", help="demo 模式使用随机模型")
    p.add_argument("--tokenizer_dir", default="models/tokenizer")
    p.add_argument("--host",          default="0.0.0.0")
    p.add_argument("--port",          type=int, default=7860)
    p.add_argument("--max_new_tokens",type=int, default=256)
    p.add_argument("--temperature",   type=float, default=0.7)
    p.add_argument("--smoke",         action="store_true", help="smoke test（只验证 import）")
    p.add_argument("--top_p",         type=float, default=0.9)
    p.add_argument("--max_history",   type=int, default=6, help="保留最近几轮对话")
    p.add_argument("--demo",          action="store_true", help="随机模型 demo 模式")
    return p.parse_args()


class ChatEngine:
    """
    对话引擎：管理多轮对话历史，调用 LLM 生成回复。

    设计：
      - respond() 将历史 + 当前消息格式化为 ChatML prompt
      - 使用 KV Cache 推理（首次全量，后续增量）
      - max_history 控制保留最近几轮（防止 prompt 过长）

    属性:
        model:          LLM 模型
        tok:            tokenizer
        device:         计算设备
        max_new_tokens: 每轮最多生成 token 数（可通过 UI 实时调整）
        temperature:    采样温度（可通过 UI 实时调整）
        top_p:          Nucleus 采样（可通过 UI 实时调整）
        max_history:    保留最近几轮对话（每轮 = user + assistant 各 1 条）
        eos:            eos token id（遇到则停止生成）
    """

    def __init__(
        self,
        model,
        tokenizer,
        device,
        max_new_tokens: int   = 256,
        temperature:    float = 0.7,
        top_p:          float = 0.9,
        max_history:    int   = 6,
    ):
        self.model          = model
        self.tok            = tokenizer
        self.device         = device
        self.max_new_tokens = max_new_tokens
        self.temperature    = temperature
        self.top_p          = top_p
        self.max_history    = max_history
        self.eos = getattr(tokenizer, 'eos_token_id', 2)

    def respond(self, message: str, history: list) -> tuple:
        """
        生成当前消息的回复。

        参数:
            message: 用户当前消息
            history: 历史对话列表 [{"role": "user/assistant", "content": "..."}, ...]

        返回:
            (response_text: str, elapsed_seconds: float)
        """
        # 构建 prompt
        prompt_parts = []
        for user_msg, asst_msg in history[-self.max_history:]:
            prompt_parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n")
            prompt_parts.append(f"<|im_start|>assistant\n{asst_msg}<|im_end|>\n")
        prompt_parts.append(f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n")
        prompt = "".join(prompt_parts)

        ids = self.tok.encode(prompt, add_special_tokens=True)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)

        self.model.eval()
        t0 = time.time()
        import torch.nn.functional as F

        generated = inp.clone()
        past_kvs  = None
        new_tokens = []

        with torch.no_grad():
            for _ in range(self.max_new_tokens):
                cur = generated if past_kvs is None else generated[:, -1:]
                out = self.model(cur, past_kvs=past_kvs, use_cache=True)
                past_kvs = out["past_kvs"]
                logits   = out["logits"][:, -1, :]

                if self.temperature != 1.0:
                    logits = logits / self.temperature
                if self.top_p < 1.0:
                    logits = _top_p_filter(logits, self.top_p)
                probs  = F.softmax(logits, dim=-1)
                next_t = torch.multinomial(probs, 1)
                generated = torch.cat([generated, next_t], dim=1)
                tok_id = next_t[0, 0].item()
                new_tokens.append(tok_id)
                if tok_id == self.eos:
                    break

        response = self.tok.decode(new_tokens, skip_special_tokens=True)
        elapsed  = time.time() - t0
        return response, elapsed


def build_ui(engine, model_info: str):
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("请安装 gradio: pip install gradio")

    def chat_fn(message, history):
        response, elapsed = engine.respond(message, history or [])
        return response

    with gr.Blocks(title="LLM From0 Chat") as demo:
        gr.Markdown(f"# LLM From0 Chat\n{model_info}")

        chatbot = gr.Chatbot(height=500, type="messages")
        msg_box = gr.Textbox(placeholder="输入消息...", show_label=False, lines=2)

        with gr.Row():
            submit_btn = gr.Button("发送", variant="primary")
            clear_btn  = gr.Button("清空")

        with gr.Accordion("生成参数", open=False):
            temp_sl = gr.Slider(0.1, 2.0, value=engine.temperature, label="Temperature")
            topp_sl = gr.Slider(0.1, 1.0, value=engine.top_p,       label="Top-p")
            maxt_sl = gr.Slider(16,  512, value=engine.max_new_tokens, step=16, label="Max New Tokens")

        def update_params(temp, top_p, max_t):
            engine.temperature    = temp
            engine.top_p          = top_p
            engine.max_new_tokens = int(max_t)

        def respond(message, history):
            if not message.strip():
                return history, ""
            response, elapsed = engine.respond(message, history or [])
            history = history or []
            history.append({"role": "user",      "content": message})
            history.append({"role": "assistant",  "content": response + f"\n\n*[{elapsed:.1f}s]*"})
            return history, ""

        submit_btn.click(respond, [msg_box, chatbot], [chatbot, msg_box])
        msg_box.submit(respond, [msg_box, chatbot], [chatbot, msg_box])
        clear_btn.click(lambda: ([], ""), None, [chatbot, msg_box])
        for sl in (temp_sl, topp_sl, maxt_sl):
            sl.change(update_params, [temp_sl, topp_sl, maxt_sl], [])

    return demo


def main():
    args = parse_args()
    log  = setup_logging()

    if args.smoke:
        log.info("=== 17-chat-ui.py smoke test ===")
        from llm_from0.model_config import get_llm_config
        cfg = get_llm_config("tiny")
        log.info(f"  [OK] 模块导入正常, LLMConfig={cfg.hidden_size}H")
        print("\n[OK] 17-chat-ui.py smoke test 通过\n")
        return

    dev_str, _, _, _ = detect_device()
    device = torch.device(dev_str)

    if args.demo or not args.model_dir:
        log.warning("使用随机初始化模型（demo 模式）")
        cfg   = get_llm_config(args.profile)
        model = LLM(cfg).to(device)

        class DemoTok:
            vocab_size=256; bos_token_id=1; eos_token_id=2
            def encode(self, text, add_special_tokens=True):
                ids=[ord(c)%256 for c in text[:200]]
                return [1]+ids+[2] if add_special_tokens else ids
            def decode(self, ids, skip_special_tokens=False):
                return "".join(chr(i) if 32<=i<127 else "" for i in ids if i not in(0,1,2))
        tok = DemoTok()
        model_info = f"Demo 模式 | profile={args.profile} | {model.count_params()['total_M']:.2f}M 参数"
    else:
        model = LLM.from_pretrained(args.model_dir, map_location=dev_str).to(device)
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        except Exception as e:
            log.error(f"tokenizer 加载失败: {e}"); sys.exit(1)
        model_info = (f"模型: {args.model_dir} | "
                      f"{model.count_params()['total_M']:.2f}M 参数 | "
                      f"设备: {device}")

    log.info(model_info)
    engine = ChatEngine(model, tok, device,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, top_p=args.top_p)

    demo = build_ui(engine, model_info)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
