"""
基于 JSON 文件的聊天历史存储（旧版，已被 chat_history_store.py 的 SQLite 方案替代）

保留此文件作为备选方案，已修复原有缺陷：
- 修复：__init__ 中 self.file_path 未定义即使用
- 修复：缺少 import os
- 修复：clear() 方法缺少 self 参数
"""

import json
import os
from typing import Sequence, List

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict


class FileChatMessageHistory(BaseChatMessageHistory):
    """基于 JSON 文件的聊天历史（全量读写，适合少量对话场景）"""

    def __init__(self, session_id: str, storage_path: str = "./chat_history"):
        self.session_id = session_id
        self.storage_path = storage_path
        self.file_path = os.path.join(self.storage_path, self.session_id)

        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)

    def add_messages(self, messages: Sequence[BaseMessage]):
        """全量读取 → 追加 → 全量写回（轻量使用场景）"""
        all_messages = list(self.messages)
        all_messages.extend(messages)

        new_messages = [message_to_dict(message) for message in all_messages]
        with open(self.file_path, 'w', encoding='utf-8') as f:
            json.dump(new_messages, f, ensure_ascii=False)

    @property
    def messages(self) -> List[BaseMessage]:
        """读取全部历史消息，文件不存在时返回空列表"""
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                messages_data = json.load(f)
            return messages_from_dict(messages_data)
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def clear(self):
        """清空当前会话历史"""
        with open(self.file_path, "w", encoding='utf-8') as f:
            json.dump([], f)


def get_history(session_id: str, storage_path: str = "./chat_history"):
    """工厂函数，供 RunnableWithMessageHistory 调用"""
    return FileChatMessageHistory(session_id, storage_path)
