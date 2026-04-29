"""
llm_from0/tokenizer.py
BPE Tokenizer 训练（基于 tokenizers 库），HuggingFace 兼容格式导出。

## 为什么从零训练 Tokenizer？
  - 定制词表：可针对中文+代码语料优化分词粒度
  - 控制词表大小：16K~32K 在中文理解和参数量之间取得平衡
  - 添加项目专用特殊 token（如 <image> 供 VLM 使用）

## 技术路线
  - 分词算法: BPE（Byte-Pair Encoding），GPT 系列同款
  - 预处理: ByteLevel（直接在字节序列上操作，天然支持所有 Unicode）
  - 解码器: ByteLevel 解码器（正确还原中文字符）
  - 后处理: TemplateProcessing（自动在序列首尾添加 <bos>/<eos>）

## 导出格式
  - tokenizer.json          (tokenizers 库格式，含词表和合并规则)
  - tokenizer_config.json   (HuggingFace 配置，指定特殊 token)
  - special_tokens_map.json (特殊 token 映射)
"""
import json
import logging
from pathlib import Path
from typing import Iterator, List, Optional

logger = logging.getLogger("llm_from0")

# ─────────────────────────────────────────────
# 特殊 Token 定义
# ─────────────────────────────────────────────

# 项目使用的全部特殊 token（必须出现在所有模型的词表中）
SPECIAL_TOKENS = [
    "<pad>",       # 填充 token（用于 batch padding）
    "<unk>",       # 未知 token（OOV 词汇的回退）
    "<bos>",       # 序列开始（Begin of Sequence）
    "<eos>",       # 序列结束（End of Sequence）
    "<image>",     # 图像占位 token（VLM 使用，替换图像区域）
    "<im_start>",  # 对话轮次开始（ChatML 格式）
    "<im_end>",    # 对话轮次结束（ChatML 格式）
]

# 快捷引用，避免硬编码字符串
PAD_TOKEN   = "<pad>"
UNK_TOKEN   = "<unk>"
BOS_TOKEN   = "<bos>"
EOS_TOKEN   = "<eos>"
IMAGE_TOKEN = "<image>"  # VLM 中代表整张图像的虚拟 token


def train_bpe_tokenizer(
    corpus_iter: Iterator[str],
    save_dir: str,
    vocab_size: int = 16000,
    min_frequency: int = 2,
    show_progress: bool = True,
) -> object:
    """
    从语料迭代器训练 BPE tokenizer，并导出为 HuggingFace 兼容格式。

    ## 训练流程
      1. 创建 BPE 模型（使用 tokenizers 库）
      2. 设置 ByteLevel 预分词器（字节级别，支持所有 Unicode）
      3. 设置 BpeTrainer（指定词表大小、最小频率、特殊 token）
      4. 从语料迭代器训练
      5. 设置 TemplateProcessing 后处理器（自动加 bos/eos）
      6. 导出 tokenizer.json、tokenizer_config.json、special_tokens_map.json

    参数:
        corpus_iter:   文本迭代器（每次 yield 一个字符串）
                       建议在迭代器中做预清洗（去重、过滤低质量文本）
        save_dir:      tokenizer 保存目录
        vocab_size:    目标词表大小（含特殊 token，通常 16K-32K）
                       中文建议 16K+，中英混合建议 32K
        min_frequency: 子词合并的最低出现次数（越大词表越保守，OOV 越少）
        show_progress: 是否显示 tqdm 训练进度条

    返回:
        Tokenizer: 训练好的 tokenizers.Tokenizer 对象

    依赖:
        pip install tokenizers transformers

    示例:
        texts = iter_jsonl("data/wiki.jsonl")
        texts = (item["text"] for item in texts)
        tok = train_bpe_tokenizer(texts, "models/tokenizer", vocab_size=32000)
    """
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
        from tokenizers.processors import TemplateProcessing
    except ImportError:
        raise ImportError(
            "请安装 tokenizers 库: pip install tokenizers\n"
            "也需要: pip install transformers"
        )

    # ── 步骤 1: 创建 BPE 模型 ────────────────────
    # unk_token: 当子词不在词表中时的回退 token
    tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))

    # ── 步骤 2: 设置 ByteLevel 预分词器 ──────────
    # add_prefix_space=False: 不在词的开头添加空格（中文不需要）
    # ByteLevel 将每个字节映射到一个可打印 Unicode 字符，因此天然支持中文
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # 解码器：将 ByteLevel 编码还原为原始 UTF-8 文本
    tok.decoder = decoders.ByteLevel()

    # ── 步骤 3: 创建训练器 ───────────────────────
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,       # 出现少于此次数的 n-gram 不合并
        special_tokens=SPECIAL_TOKENS,     # 特殊 token 保证在词表前面（固定 id）
        show_progress=show_progress,
        # initial_alphabet: 确保所有 256 个字节都在词表中，防止 OOV
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # ── 步骤 4: 训练 ─────────────────────────────
    # train_from_iterator 支持惰性迭代器，不需要把语料全部加载到内存
    logger.info(f"开始训练 BPE tokenizer，目标词表大小: {vocab_size}...")
    tok.train_from_iterator(corpus_iter, trainer=trainer)
    logger.info(f"训练完成，实际词表大小: {tok.get_vocab_size()}")

    # ── 步骤 5: 设置后处理器（自动加 bos/eos）────
    bos_id = tok.token_to_id(BOS_TOKEN)
    eos_id = tok.token_to_id(EOS_TOKEN)
    if bos_id is not None and eos_id is not None:
        # TemplateProcessing 模板说明：
        #   single:  单序列 → <bos> A <eos>
        #   pair:    双序列 → <bos> A <eos> B <eos>（用于 NSP 等任务）
        tok.post_processor = TemplateProcessing(
            single=f"{BOS_TOKEN}:0 $A:0 {EOS_TOKEN}:0",
            pair=f"{BOS_TOKEN}:0 $A:0 {EOS_TOKEN}:0 $B:0 {EOS_TOKEN}:0",
            special_tokens=[
                (BOS_TOKEN, bos_id),
                (EOS_TOKEN, eos_id),
            ],
        )
    else:
        logger.warning("bos/eos token id 未找到，跳过 TemplateProcessing 设置")

    # ── 步骤 6: 保存文件 ─────────────────────────
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # 保存核心 tokenizer 文件（含词表、合并规则、特殊 token 等）
    tok_path = str(Path(save_dir) / "tokenizer.json")
    tok.save(tok_path)

    # tokenizer_config.json：HuggingFace AutoTokenizer 所需
    # 指定 tokenizer 类名和特殊 token，使 AutoTokenizer.from_pretrained() 能正确加载
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "unk_token": UNK_TOKEN,
        "pad_token": PAD_TOKEN,
        "model_max_length": 2048,                         # 序列长度上限（HF 用）
        "additional_special_tokens": ["<image>", "<im_start>", "<im_end>"],
    }
    with open(Path(save_dir) / "tokenizer_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # special_tokens_map.json：特殊 token 名称到字符串的映射
    stmap = {
        "bos_token":  BOS_TOKEN,
        "eos_token":  EOS_TOKEN,
        "unk_token":  UNK_TOKEN,
        "pad_token":  PAD_TOKEN,
        "additional_special_tokens": ["<image>", "<im_start>", "<im_end>"],
    }
    with open(Path(save_dir) / "special_tokens_map.json", "w", encoding="utf-8") as f:
        json.dump(stmap, f, ensure_ascii=False, indent=2)

    logger.info(f"Tokenizer 保存到: {save_dir}（vocab_size={tok.get_vocab_size()}）")
    return tok


def load_hf_tokenizer(tokenizer_dir: str):
    """
    使用 HuggingFace transformers.AutoTokenizer 加载已训练的 tokenizer。

    参数:
        tokenizer_dir: tokenizer 目录路径（包含 tokenizer.json 等文件）

    返回:
        transformers.PreTrainedTokenizerFast: 加载好的 tokenizer 实例

    依赖:
        pip install transformers
    """
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("请安装 transformers: pip install transformers")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    logger.info(f"Tokenizer 加载: {tokenizer_dir}, vocab_size={tok.vocab_size}")
    return tok


def evaluate_tokenizer(tokenizer_dir: str, samples: Optional[List[str]] = None):
    """
    评估训练好的 tokenizer 质量，输出压缩率、UNK 比例、特殊 token 完整性。

    评估指标：
      - 字/token 比（压缩率）：越高说明对中文越友好（理想值 1.5~2.0）
      - unk 数量：越少越好（理想为 0）
      - 特殊 token id：确认所有特殊 token 都在词表中

    参数:
        tokenizer_dir: tokenizer 目录
        samples:       测试文本列表（None = 使用内置测试文本）

    返回:
        tokenizer 实例
    """
    tok = load_hf_tokenizer(tokenizer_dir)

    # 默认测试文本覆盖：中文、英文、代码、数学公式
    if samples is None:
        samples = [
            "你好，世界！这是一段中文测试文本，用于验证 tokenizer 的中文压缩能力。",
            "Hello, this is an English test sentence. The tokenizer should handle it well.",
            "def fibonacci(n): return n if n <= 1 else fibonacci(n-1)+fibonacci(n-2)",
            "1+1=2, sin(π/2)=1, ∫₀¹xdx=0.5，这道题考察数学公式的 tokenize 效果。",
            "今天天气不错，我们去公园散步吧。明天可能会下雨，记得带伞。",
        ]

    logger.info("─" * 50)
    logger.info("Tokenizer 评估结果：")
    logger.info(f"  词表大小: {tok.vocab_size}")
    logger.info(f"  模型最大长度: {tok.model_max_length}")
    logger.info("")

    for i, s in enumerate(samples, 1):
        ids = tok.encode(s)
        # 统计 unk 数量（特殊情况：unk_token_id 可能为 None）
        unk = ids.count(tok.unk_token_id) if tok.unk_token_id is not None else 0
        # 字符/token 比（压缩率，中文理想 >= 1.5）
        ratio = len(s) / max(len(ids), 1)
        # 验证解码是否能还原原文（完整性检查）
        decoded = tok.decode(ids, skip_special_tokens=True)
        ok = "✓" if s.strip() == decoded.strip() else "✗"
        logger.info(f"  [{i}] {s[:30]}{'...' if len(s) > 30 else ''}")
        logger.info(f"      token 数={len(ids)}, unk={unk}, "
                    f"字/token={ratio:.2f}, 完整还原={ok}")

    # 检查每个特殊 token 是否都在词表中
    logger.info("")
    logger.info("  特殊 token 检查：")
    all_ok = True
    for st in SPECIAL_TOKENS:
        idx = tok.convert_tokens_to_ids(st)
        # unk_token_id 说明该 token 不在词表中
        status = "✓" if idx != tok.unk_token_id else "✗ (映射到 unk)"
        logger.info(f"    {st:20s} → id={idx}  {status}")
        if idx == tok.unk_token_id:
            all_ok = False
    if all_ok:
        logger.info("  所有特殊 token 均在词表中 ✓")
    else:
        logger.warning("  部分特殊 token 缺失，请检查训练配置！")

    logger.info("─" * 50)
    return tok
