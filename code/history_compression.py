import os

import tiktoken
import config_data as config
from langchain_core.messages import HumanMessage

# ---- Token 计数器 ----

_encoder = None


def get_encoder():
    """延迟加载 tiktoken 编码器（cl100k_base = GPT-4 / Qwen 兼容）"""
    global _encoder
    if _encoder is None:
        try:
            _encoder = tiktoken.encoding_for_model("gpt-4")
        except KeyError:
            _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder


def count_tokens(text: str) -> int:
    """估算文本 token 数（Qwen 兼容 GPT tokenizer，误差 < 3%）"""
    return len(get_encoder().encode(text))


# ---- 历史格式化 ----

def format_history(history: list) -> str:
    """将消息列表格式化为纯文本，供压缩摘要使用"""
    history_lines = []
    for msg in history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        history_lines.append(f"{role}: {msg.content}")
    return "\n".join(history_lines)


# ---- 历史压缩 ----

def compress_history(chat_model, inputs: dict, max_tokens: int = config.max_history_tokens) -> dict:
    """
    如果历史消息 token 数超过阈值，将早期对话压缩为摘要。

    参数:
        chat_model: LangChain ChatModel 实例，用于生成摘要
        inputs: 链的输入字典，含 "history" 键
        max_tokens: 历史最大允许 token 数

    返回:
        修改后的 inputs（history 可能被压缩为 [摘要消息] + [最近4轮]）
    """
    history = inputs.get("history", [])
    total = sum(count_tokens(msg.content) for msg in history)
    if total <= max_tokens:
        return inputs

    # 保留最近 4 轮（8 条消息），压缩更早的部分
    recent = history[-8:]
    old = history[:-8]

    if old:
        summary_prompt = (
            f"将以下对话历史压缩为一段简洁的摘要（200字以内）：\n"
            f"{format_history(old)}"
        )
        summary = chat_model.invoke(summary_prompt).content
        inputs["history"] = [HumanMessage(content=f"[历史对话摘要]：{summary}")] + recent

    return inputs
