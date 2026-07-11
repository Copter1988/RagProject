# ============================================================================
# file_history_store.py — 文件式聊天历史存储
# 将 LangChain 的对话消息持久化到本地 JSON 文件，支持多轮对话记忆
# ============================================================================

import json
from typing import Sequence, List
import os

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

class FileChatMessageHistory(BaseChatMessageHistory):
    """
    基于文件存储的聊天历史记录类

    继承 LangChain 的 BaseChatMessageHistory，将对话消息以 JSON 格式
    保存到本地文件。每个会话（session_id）对应一个独立文件。

    文件格式: JSON 数组，每项为 LangChain 消息字典
    """

    def __init__(self, session_id, storage_path):
        """
        初始化文件聊天历史

        参数:
            session_id: 会话唯一标识（如时间戳 "20260710_160338"）
            storage_path: 存储目录路径（如 "./chat_history"）
        """
        self.session_id = session_id
        self.storage_path = storage_path
        # 拼接完整文件路径: storage_path/session_id
        self.file_path = os.path.join(self.storage_path, self.session_id)

        # 确保存储目录存在
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)

    def add_messages(self, messages: Sequence[BaseMessage]):
        """
        追加消息到历史记录

        读取现有消息 → 追加新消息 → 完整写回文件。
        每次写入都是全量写入，保证数据一致性。

        参数:
            messages: LangChain BaseMessage 序列（HumanMessage / AIMessage）
        """
        all_messages = list(self.messages)        # 读取已有消息
        all_messages.extend(messages)              # 追加新消息

        # 将消息对象转为可序列化的字典格式
        new_message = [message_to_dict(message) for message in all_messages]
        with open(self.file_path, 'w', encoding='utf-8') as f:
            json.dump(new_message, f)

    @property
    def messages(self) -> List[BaseMessage]:
        """
        读取全部历史消息

        返回:
            消息对象列表。文件不存在或格式损坏时返回空列表。
        """
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                messages_data = json.load(f)
            # 将字典列表还原为 LangChain 消息对象
            return messages_from_dict(messages_data)
        except:
            return []

    def clear(self):
        """清空当前会话的所有历史消息"""
        with open(self.file_path, "w", encoding='utf-8') as f:
            json.dump([], f)


def get_history(session_id):
    """
    工厂函数：根据会话 ID 创建 FileChatMessageHistory 实例

    此函数供 LangChain 的 RunnableWithMessageHistory 调用，
    LangChain 要求传入一个可调用对象来获取历史记录。

    参数:
        session_id: 会话唯一标识

    返回:
        FileChatMessageHistory 实例
    """
    return FileChatMessageHistory(session_id, "./chat_history")