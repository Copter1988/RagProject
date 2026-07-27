import json
from typing import Sequence, List
import os
import sqlite3

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage,message_to_dict,messages_from_dict

from config_data import db_path as _default_db_path

class FileChatMessageHistory(BaseChatMessageHistory):
    """SQLite 持久化的聊天历史（类名保持不变，内部从 JSON 文件改为 SQLite）"""

    def __init__(self, session_id, db_path=_default_db_path):
        self.session_id = session_id
        self.conn=sqlite3.connect(db_path,check_same_thread=False)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  session_id TEXT NOT NULL,
                  type TEXT NOT NULL,
                  content TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id, id)"
        )

    def add_messages(self, messages: Sequence[BaseMessage]):
        for msg in messages:
            self.conn.execute(
                "INSERT INTO messages (session_id, type, content) VALUES (?, ?, ?)",
                (self.session_id,msg.type,msg.content),
            )
        self.conn.commit()

    @property
    def messages(self) -> List[BaseMessage]:
        """读取全部历史消息，文件不存在时返回空列表"""
        rows=self.conn.execute(
            "SELECT type, content FROM messages WHERE session_id = ? ORDER BY id",
            (self.session_id,),
        ).fetchall()
        result=[]
        for msg_type,content in rows:
            if msg_type=="human":
                result.append(HumanMessage(content=content))
            elif msg_type=="ai":
                result.append(AIMessage(content=content))
            else:
                result.append(HumanMessage(content=content))
        return result

    def clear(self):
        """清空当前会话历史"""
        self.conn.execute(
            "DELETE FROM messages WHERE session_id = ?", 
            (self.session_id,)
        )
        self.conn.commit()

    def __del__(self):
        if hasattr(self,"conn") and self.conn:
            try:
                self.conn.close()
            except Exception:
                pass


def get_history(session_id):
    """工厂函数，供 RunnableWithMessageHistory 调用"""
    return FileChatMessageHistory(session_id)

def list_sessions(db_path=_default_db_path)->list[str]:
    """列出所有会话id"""
    conn=sqlite3.connect(db_path)
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL, type TEXT NOT NULL, content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        rows = conn.execute(
            "SELECT session_id FROM messages GROUP BY session_id ORDER BY MAX(id) DESC"
          ).fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()

def get_session_preview(session_id:str,db_path=_default_db_path)->str:
    """取第一条用户消息的前40字符"""
    conn=sqlite3.connect(db_path)
    try:
        row=conn.execute(
            "SELECT content FROM messages WHERE session_id = ? AND type = 'human' ORDER BY id LIMIT 1",
            (session_id,),
        ).fetchone()
        if row:
            c=row[0]
            return c[:40]+"..." if len(c)>40 else c
        return ""
    finally:
        conn.close()

def delete_session(session_id:str,db_path=_default_db_path)->None:
    """删除会话"""
    conn=sqlite3.connect(db_path)
    try:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.commit()
    finally:
        conn.close()