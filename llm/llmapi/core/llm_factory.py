"""LLM 工厂 + Chat 适配器（重构自根目录 llm_factory.py）

主要改进：
1. LLMChatAdapter 中的 tool 响应块改用强类型 dataclass（TextBlock / ToolUseBlock / LLMResponse）
2. LLMFactory._instances 改为实例方法级别，避免全局状态污染
"""
import json
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.language_models.llms import LLM
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.base import LLMResponse, TextBlock, ToolUseBlock
from core.plugin import Plugin, ReplaceImagePlugin
from core.registry import get_supported_models
from utils.log import logger
from utils.text import safe_literal_eval


class LLMChatAdapter:
    """将 LLM 包装成具有 appendSystemInfo / chat / chat_with_tools 的统一接口"""

    def __init__(self, llm: LLM, keep_messages_count: int = 20) -> None:
        self.llm = llm
        self.system_info = ""
        self.keep_messages_count = keep_messages_count
        try:
            self.plugins: List[Plugin] = [ReplaceImagePlugin()]
        except Exception as e:
            logger.warning(f"插件初始化失败: {e}")
            self.plugins = []

    def appendSystemInfo(self, system_info: str) -> None:
        self.system_info = system_info

    def chat(
        self,
        prompt: str,
        image: str = None,
        messages: List[Dict[str, str]] = None,
        **kwargs,
    ) -> Tuple[bool, str]:
        """单轮 / 多轮对话

        Returns:
            (success: bool, response_text: str)
        """
        history_messages = messages if messages else (
            prompt if isinstance(prompt, list) else None
        )

        try:
            for plugin in self.plugins:
                prompt = plugin.process_input(prompt)
        except Exception as e:
            logger.warning(f"插件处理输入失败: {e}")

        success = True
        response = None
        try:
            langchain_msgs = self._build_langchain_messages(history_messages, prompt)
            logger.info(
                f"[chat] messages={len(langchain_msgs)}, prompt_len={len(str(prompt))}"
            )
            response = self.llm.invoke(langchain_msgs, image=image, **kwargs)
        except Exception as e:
            success = False
            response = f"LLM调用出错: {e}"
            logger.error(response)

        if success:
            try:
                for plugin in self.plugins:
                    response = plugin.process_output(response)
            except Exception as e:
                logger.warning(f"插件处理输出失败: {e}")

        return success, response

    def _build_langchain_messages(
        self,
        history_messages: Optional[List[Dict[str, str]]],
        prompt_text: str,
    ) -> List:
        msgs = []
        if self.system_info:
            msgs.append(SystemMessage(content=self.system_info))

        if not history_messages:
            msgs.append(HumanMessage(content=prompt_text))
            return msgs

        recent = (
            history_messages[-self.keep_messages_count:]
            if len(history_messages) > self.keep_messages_count
            else history_messages
        )
        for msg in recent:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                msgs.append(SystemMessage(content=content))
            elif role == "assistant":
                msgs.append(AIMessage(content=content))
            else:
                msgs.append(HumanMessage(content=content))
        return msgs

    def literal_eval(self, response, replace_list: List[str] = None) -> Any:
        return safe_literal_eval(response, replace_list)

    def chat_with_tools(
        self,
        prompt: str = "",
        messages: List[Dict[str, str]] = None,
        tools: List[Dict] = None,
        system: str = None,
        **kwargs,
    ) -> LLMResponse:
        """支持工具调用的对话接口，返回 LLMResponse（强类型）"""
        if system:
            self.appendSystemInfo(system)

        # 标准化 tools 格式为 OpenAI function 格式
        converted_tools = []
        if tools:
            for t in tools:
                if not isinstance(t, dict):
                    continue
                if "type" in t and t["type"] == "function":
                    converted_tools.append(t)
                elif "input_schema" in t:
                    converted_tools.append({
                        "type": "function",
                        "function": {
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "parameters": t.get("input_schema", {}),
                        },
                    })
                else:
                    converted_tools.append({
                        "type": "function",
                        "function": {
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "parameters": t.get("parameters", {}),
                        },
                    })

        try:
            success, content = self.chat(
                prompt=prompt,
                messages=messages,
                tools=converted_tools,
                **kwargs,
            )
        except Exception as e:
            success, content = False, str(e)

        blocks: List[Any] = []
        stop_reason = "end_turn"

        if success:
            try:
                data = json.loads(content)
                is_tool_call = False
                tool_list = []

                if (
                    isinstance(data, dict)
                    and "tool_calls" in data
                    and isinstance(data["tool_calls"], list)
                ):
                    is_tool_call = True
                    stop_reason = "tool_use"
                    if data.get("content"):
                        blocks.append(TextBlock(text=data["content"]))
                    tool_list = data["tool_calls"]
                elif (
                    isinstance(data, list)
                    and data
                    and isinstance(data[0], dict)
                    and ("function" in data[0] or "type" in data[0])
                ):
                    is_tool_call = True
                    stop_reason = "tool_use"
                    tool_list = data

                if is_tool_call:
                    for tc in tool_list:
                        if "function" in tc:
                            func_data = tc["function"]
                            args = func_data["arguments"]
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except Exception:
                                    pass
                            blocks.append(
                                ToolUseBlock(
                                    id=tc.get("id", "call_1"),
                                    name=func_data["name"],
                                    input=args,
                                )
                            )
                else:
                    blocks.append(TextBlock(text=content))
            except Exception:
                blocks.append(TextBlock(text=content))
        else:
            blocks.append(TextBlock(text=f"Error: {content}"))

        return LLMResponse(content=blocks, stop_reason=stop_reason)


class LLMFactory:
    """LLM 工厂，支持实例级别缓存（避免全局状态污染）"""

    def __init__(self):
        self._instances: Dict[Tuple[str, str], LLM] = {}

    def create(
        self,
        model_type: str,
        model_name: Optional[str] = None,
        temperature: Optional[float] = 0.6,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = 60000,
        **kwargs,
    ) -> LLM:
        if temperature is not None and not 0 <= temperature <= 2:
            raise ValueError("temperature 必须在 0 到 2 之间")
        if top_p is not None and not 0 <= top_p <= 1:
            raise ValueError("top_p 必须在 0 到 1 之间")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens 必须大于 0")

        key = (str(model_type).lower().strip(), str(model_name or "").lower().strip())
        if key in self._instances:
            return self._instances[key]

        supported = get_supported_models()
        model_class = supported.get(model_type)
        if not model_class:
            raise ValueError(
                f"不支持的模型类型: {model_type}，支持: {list(supported.keys())}"
            )

        logger.info(
            f"====== 创建 {model_type} 模型: {model_name} "
            f"(temp={temperature}, top_p={top_p}, max_tokens={max_tokens})"
        )
        instance = model_class(
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            **kwargs,
        )
        self._instances[key] = instance
        return instance


# 默认全局工厂实例（向后兼容）
_default_factory = LLMFactory()


def create_llm(
    model_type: str,
    model_name: Optional[str] = None,
    temperature: Optional[float] = 0.6,
    top_p: Optional[float] = None,
    max_tokens: Optional[int] = 60000,
    **kwargs,
) -> LLM:
    """便捷函数，使用默认全局工厂创建 LLM"""
    return _default_factory.create(
        model_type=model_type,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        **kwargs,
    )
