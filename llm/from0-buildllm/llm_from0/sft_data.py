"""
llm_from0/sft_data.py
SFT（监督微调）数据处理：格式统一、chat template、label mask 构建、质量过滤。

## SFT 数据处理的核心挑战
  预训练时，所有 token 的 loss 都会参与计算（next-token prediction）。
  而 SFT 时，我们只希望模型学习 **assistant 的回答**，
  对 system prompt 和 user 输入的位置 **不计算 loss**（设为 ignore_index=-100）。
  这种选择性训练就是 Label Masking。

## Chat Template（对话模板）
  不同开源模型使用不同的对话格式，本项目统一使用 ChatML 格式：
    <|im_start|>system
    你是一个有用的助手。<|im_end|>
    <|im_start|>user
    请介绍一下 Transformer。<|im_end|>
    <|im_start|>assistant
    Transformer 是...（这部分计算 loss）<|im_end|>

## 支持的输入格式
  - Alpaca 格式：{"instruction": "...", "input": "...", "output": "..."}
  - ShareGPT 格式：{"conversations": [{"from": "human", "value": "..."}, ...]}
  - 标准格式：{"messages": [{"role": "user", "content": "..."}, ...]}
  所有格式都会被 normalize_sample() 转换为标准 messages 格式。
"""
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import torch
from torch.utils.data import Dataset

logger = logging.getLogger("llm_from0")


# ─────────────────────────────────────────────
# Chat Template 定义
# ─────────────────────────────────────────────

# ChatML 格式对话模板
# 参考：https://huggingface.co/docs/transformers/chat_templating
CHAT_TEMPLATE = {
    "system_start":    "<|im_start|>system\n",    # system 角色开始标记
    "system_end":      "<|im_end|>\n",             # system 角色结束标记
    "user_start":      "<|im_start|>user\n",       # user 角色开始标记
    "user_end":        "<|im_end|>\n",             # user 角色结束标记
    "assistant_start": "<|im_start|>assistant\n",  # assistant 角色开始标记
    "assistant_end":   "<|im_end|>",               # assistant 角色结束标记（无换行，方便 mask）
}


def messages_to_text(messages: List[Dict], system: str = "") -> str:
    """
    将 messages 列表转换为 ChatML 格式的字符串。

    参数:
        messages: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
        system:   系统提示词（可选）

    返回:
        str: 完整的 ChatML 格式对话文本

    示例:
        messages_to_text(
            [{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"}],
            system="你是助手"
        )
        → "<|im_start|>system\n你是助手<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n你好！<|im_end|>"
    """
    parts = []
    # 可选的 system prompt
    if system:
        parts.append(CHAT_TEMPLATE["system_start"] + system + CHAT_TEMPLATE["system_end"])

    # 按角色逐条拼接
    for msg in messages:
        role    = msg.get("role", "user")
        content = msg.get("content", "")
        if role in ("user", "human"):
            parts.append(CHAT_TEMPLATE["user_start"] + content + CHAT_TEMPLATE["user_end"])
        elif role in ("assistant", "gpt", "model"):
            parts.append(CHAT_TEMPLATE["assistant_start"] + content + CHAT_TEMPLATE["assistant_end"])
        # 其他角色（如 tool/function）暂时跳过

    return "".join(parts)


def build_labels_with_mask(
    input_ids: List[int],
    tokenizer,
    messages: List[Dict],
    system: str = "",
    ignore_index: int = -100,
) -> List[int]:
    """
    构建 SFT 训练标签，只保留 assistant 回答部分，其余设为 ignore_index。

    ## 算法思路
      1. 初始化 labels = [-100, -100, ..., -100]（全部忽略）
      2. 找到 assistant_start 标记在 input_ids 中的位置
      3. 从该位置开始，到对应 assistant_end 之间的 token 设为真实标签
      4. 重复直到处理完所有轮次

    ## 为什么要这样做？
      cross_entropy(ignore_index=-100) 会跳过标签为 -100 的位置，
      因此模型只会在 assistant 的回答部分更新梯度，
      不会学习去"生成"用户输入或系统提示。

    参数:
        input_ids:     整个对话序列的 token id 列表
        tokenizer:     用于将 assistant_start/end 字符串转换为 token ids
        messages:      消息列表（用于计数 assistant 轮次，当前实现中未直接用）
        system:        系统提示（用于完整性，当前实现中未直接用）
        ignore_index:  忽略位置的标签值（PyTorch cross_entropy 的标准值是 -100）

    返回:
        List[int]: 与 input_ids 等长的标签列表，非 assistant 位置为 -100
    """
    # 初始化全部为 ignore_index
    labels = [ignore_index] * len(input_ids)

    # 将 assistant 标记字符串转换为 token ids（用于模式匹配）
    ast_start_str = CHAT_TEMPLATE["assistant_start"]
    ast_end_str   = CHAT_TEMPLATE["assistant_end"]
    ast_start_ids = tokenizer.encode(ast_start_str, add_special_tokens=False)
    ast_end_ids   = tokenizer.encode(ast_end_str,   add_special_tokens=False)

    # 在 input_ids 中扫描所有 assistant 段落
    i = 0
    while i < len(input_ids):
        # 尝试匹配 assistant_start 标记
        if input_ids[i:i + len(ast_start_ids)] == ast_start_ids:
            # 找到 assistant 开始位置，j 指向 assistant 内容的起始
            j = i + len(ast_start_ids)
            # 向前扫描，找 assistant_end 标记
            while j < len(input_ids):
                if input_ids[j:j + len(ast_end_ids)] == ast_end_ids:
                    # 将 assistant_end token 也纳入标签（学习生成 <|im_end|>）
                    for k in range(j, min(j + len(ast_end_ids), len(labels))):
                        labels[k] = input_ids[k]
                    i = j + len(ast_end_ids)  # 跳过 end 标记，继续扫描
                    break
                # assistant 内容 token：设为真实标签（参与 loss 计算）
                labels[j] = input_ids[j]
                j += 1
            else:
                # 未找到 assistant_end（序列被截断），停止扫描
                i = j
        else:
            i += 1

    return labels


# ─────────────────────────────────────────────
# 数据格式统一转换
# ─────────────────────────────────────────────

def normalize_sample(sample: dict) -> Optional[dict]:
    """
    将多种主流 SFT 数据格式统一转换为标准格式：
        {"messages": [{"role": ..., "content": ...}], "system": ""}

    支持的输入格式：
      1. Alpaca 格式（Self-Instruct 风格）：
         {"instruction": "...", "input": "...", "output": "..."}
      2. ShareGPT 格式（多轮对话）：
         {"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
      3. 已规范化格式（直接使用）：
         {"messages": [{"role": "user", "content": "..."}, ...]}

    参数:
        sample: 原始数据字典

    返回:
        标准格式字典，None 表示无法识别格式
    """
    # ── Alpaca 格式 ───────────────────────────────
    if "instruction" in sample:
        inp    = sample.get("input", "")
        # 若有输入文本（input 字段），拼接到 instruction 后
        prompt = sample["instruction"] + ("\n" + inp if inp else "")
        return {
            "messages": [
                {"role": "user",      "content": prompt},
                {"role": "assistant", "content": sample.get("output", "")},
            ],
            "system": sample.get("system", ""),
        }

    # ── ShareGPT 格式 ─────────────────────────────
    if "conversations" in sample:
        msgs = []
        for turn in sample["conversations"]:
            role = turn.get("from", "human")
            if role in ("human", "user"):
                msgs.append({"role": "user",      "content": turn.get("value", "")})
            else:
                # gpt/assistant/model 等均视为 assistant
                msgs.append({"role": "assistant", "content": turn.get("value", "")})
        return {"messages": msgs, "system": sample.get("system", "")}

    # ── 已规范化格式 ──────────────────────────────
    if "messages" in sample:
        return {
            "messages": sample["messages"],
            "system":   sample.get("system", ""),
        }

    logger.warning(f"无法识别数据格式，已知字段: {list(sample.keys())}")
    return None


# ─────────────────────────────────────────────
# 样本质量过滤
# ─────────────────────────────────────────────

def filter_sft_sample(
    sample: dict,
    min_len: int = 5,
    max_len: int = 4096,
) -> bool:
    """
    SFT 样本质量过滤，返回 True 表示保留，False 表示丢弃。

    过滤规则：
      1. messages 不能为空
      2. 最后一条消息必须是 assistant（否则缺少训练目标）
      3. 所有消息内容的总长度在 [min_len, max_len] 之间
      4. assistant 的最后一条回答不能是空白或无效占位符

    参数:
        sample:  已规范化的样本字典（含 "messages" 字段）
        min_len: 内容总字符数下限
        max_len: 内容总字符数上限

    返回:
        bool: True = 保留，False = 过滤
    """
    msgs = sample.get("messages", [])

    # 规则 1：消息不为空
    if not msgs:
        return False

    # 规则 2：最后一条必须是 assistant（确保有训练目标）
    last_role = msgs[-1].get("role", "")
    if last_role not in ("assistant", "gpt", "model"):
        return False

    # 规则 3：总长度过滤
    total_len = sum(len(m.get("content", "")) for m in msgs)
    if total_len < min_len or total_len > max_len:
        return False

    # 规则 4：assistant 回答不能是空白或无效占位符
    last_content = msgs[-1].get("content", "").strip()
    if not last_content or last_content in ("[empty]", "NULL", "N/A", ""):
        return False

    return True


def process_sft_data(
    input_paths: List[str],
    output_dir: str,
    tokenizer,
    max_len: int = 2048,
    valid_ratio: float = 0.02,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> dict:
    """
    完整 SFT 数据处理 Pipeline，输出 sft_train.jsonl, sft_valid.jsonl, sft_meta.json。

    ## Pipeline 步骤
      1. 从多个路径流式读取数据（支持 jsonl/json/parquet 等）
      2. normalize_sample() 转换为标准格式
      3. filter_sft_sample() 质量过滤
      4. shuffle + train/valid 分割
      5. 保存为 JSONL 格式（每行一个 JSON 对象，方便 SFTDataset 加载）

    ## 为什么用 JSONL 而不是 .bin？
      SFT 数据量通常较小（万~十万级），且每条样本长度不同，
      JSONL 更灵活，便于人工检查和修改。

    参数:
        input_paths: 输入数据文件/目录路径列表
        output_dir:  输出目录
        tokenizer:   用于后续 SFTDataset（此函数中不实际 tokenize）
        max_len:     保存时的最大长度限制（超长样本不过滤，由 SFTDataset 截断）
        valid_ratio: 验证集比例（默认 2%）
        max_samples: 最大处理样本数（None = 全部）
        seed:        随机种子

    返回:
        dict: {"train": int, "valid": int} 样本统计
    """
    import random
    random.seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    from .utils import iter_file, iter_dir

    # 读取并处理所有数据
    samples = []
    for path in input_paths:
        p = Path(path)
        src = iter_dir(str(p)) if p.is_dir() else iter_file(str(p))
        for item in src:
            if max_samples and len(samples) >= max_samples:
                break
            if not isinstance(item, dict):
                continue
            normalized = normalize_sample(item)
            if normalized and filter_sft_sample(normalized):
                samples.append(normalized)

    logger.info(f"SFT 有效样本总数: {len(samples):,}")

    # shuffle + split
    random.shuffle(samples)
    n_valid  = max(1, int(len(samples) * valid_ratio))
    valid_s  = samples[:n_valid]
    train_s  = samples[n_valid:]

    # 保存为 JSONL 格式
    for split, data in [("train", train_s), ("valid", valid_s)]:
        out_path = Path(output_dir) / f"sft_{split}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for s in data:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        logger.info(f"SFT {split}: {len(data):,} 样本 → {out_path}")

    # 保存统计元信息
    meta = {"train": len(train_s), "valid": len(valid_s)}
    with open(Path(output_dir) / "sft_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


# ─────────────────────────────────────────────
# SFT Dataset
# ─────────────────────────────────────────────

class SFTDataset(Dataset):
    """
    SFT 训练 Dataset，从 JSONL 文件加载样本并在线 tokenize。

    ## 实现方式（在线 tokenize vs 离线预计算）
      - 在线 tokenize：每次 __getitem__ 时临时 tokenize，内存占用小
        缺点：I/O 和 tokenize 可能成为瓶颈（可用 num_workers 并行缓解）
      - 离线预计算：预先 tokenize 所有样本保存，训练时直接读取
        缺点：需要额外存储空间，更改 max_len 需重新预处理

      本实现采用在线方式（数据量不超大时足够快）

    参数:
        jsonl_path: sft_train.jsonl 或 sft_valid.jsonl 路径
        tokenizer:  HuggingFace tokenizer 或兼容对象
        max_len:    最大 token 序列长度（超长截断）
    """

    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 2048):
        self.samples   = []
        self.tokenizer = tokenizer
        self.max_len   = max_len

        # 加载全部样本到内存（SFT 数据量通常 < 100MB，可接受）
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        logger.info(f"SFTDataset: {len(self.samples):,} 样本 ← {jsonl_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回第 idx 个样本的 input_ids 和 labels（已做 label mask）。

        处理流程：
          1. messages_to_text() 将对话转为 ChatML 字符串
          2. tokenizer.encode() 转为 token ids
          3. 截断到 max_len（防止显存溢出）
          4. build_labels_with_mask() 构建 label mask（非 assistant 位置 = -100）
          5. 转为 torch.Tensor 返回

        返回:
            dict: {"input_ids": Tensor[T], "labels": Tensor[T]}
        """
        s = self.samples[idx]
        # 将消息列表转为 ChatML 格式字符串
        text = messages_to_text(s["messages"], s.get("system", ""))
        # tokenize（add_special_tokens=True 会加 bos token）
        ids  = self.tokenizer.encode(text, add_special_tokens=True)
        # 截断（保留前 max_len 个 token）
        ids  = ids[:self.max_len]
        # 构建 label mask（assistant 回答区域才计算 loss）
        labels = build_labels_with_mask(
            ids, self.tokenizer, s["messages"], s.get("system", "")
        )
        # 转为 int64 tensor（PyTorch 要求 long 类型）
        return {
            "input_ids": torch.tensor(ids,    dtype=torch.long),
            "labels":    torch.tensor(labels, dtype=torch.long),
        }


def sft_collate_fn(batch: List[Dict], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """
    SFT DataLoader 的 collate 函数：将变长样本 pad 到同一长度。

    策略：
      - input_ids：右侧 pad 0（或指定 pad_id）
      - labels：右侧 pad -100（pad 位置不计算 loss）

    参数:
        batch:  __getitem__ 返回的样本列表
        pad_id: input_ids 的 padding token id（通常为 tokenizer.pad_token_id）

    返回:
        dict: {"input_ids": [B, T_max], "labels": [B, T_max]}
    """
    # 找到 batch 中最长的序列长度
    max_len = max(b["input_ids"].size(0) for b in batch)

    # 预分配 padded tensor
    # input_ids：填 pad_id（模型 embedding 会正常处理）
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    # labels：填 -100（cross_entropy 会自动忽略这些位置）
    labels    = torch.full((len(batch), max_len), -100,   dtype=torch.long)

    for i, b in enumerate(batch):
        T = b["input_ids"].size(0)
        input_ids[i, :T] = b["input_ids"]   # 左对齐填入真实 token
        labels[i, :T]    = b["labels"]       # 左对齐填入真实标签

    return {"input_ids": input_ids, "labels": labels}
