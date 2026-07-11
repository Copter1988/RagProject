# ============================================================================
# app.py — Streamlit 主应用入口
# 提供知识库管理和智能问答两个页面，以及会话管理功能
# ============================================================================

# ---------------------------------------------------------------------------
# SSL 证书补丁（仅 Windows 需要）
# Windows 系统证书存储有时会损坏，导致 HTTPS 请求失败。
# 此处用 certifi 的 CA bundle 替换默认 SSL 上下文，确保 API 调用正常。
# ---------------------------------------------------------------------------
import ssl
import certifi

_original_create_default_context = ssl.create_default_context


def _patched_create_default_context(*args, **kwargs):
    """始终使用 certifi 的 CA bundle，避免读取 Windows 损坏的证书存储"""
    if 'cafile' not in kwargs and 'cadata' not in kwargs and 'capath' not in kwargs:
        kwargs['cafile'] = certifi.where()
    return _original_create_default_context(*args, **kwargs)


ssl.create_default_context = _patched_create_default_context
# ---------------------------------------------------------------------------

from datetime import datetime
import json
import os
import time
from pathlib import Path

import streamlit as st
from knowledge_base import KnowledgeBaseService
from rag import RagService
import config_data as config
from file_history_store import get_history
from app_file_uploader import render_file_uploader
from app_qa import render_qa

# ---- Streamlit 页面全局配置 ----
st.set_page_config(page_title="智能知识库系统", page_icon="📚", layout="wide")


# ============================================================================
# 会话 ID 工具函数
# ============================================================================

def now_session_id() -> str:
    """
    生成新的会话 ID（基于当前时间戳）

    返回:
        格式为 "YYYYMMDD_HHMMSS" 的字符串，如 "20260710_160338"
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_session_label(session_id: str) -> str:
    """
    将会话 ID 格式化为可读的日期时间标签

    参数:
        session_id: 原始会话 ID（"YYYYMMDD_HHMMSS"）

    返回:
        格式化后的标签，如 "2026-07-10 16:03:38"
    """
    try:
        dt = datetime.strptime(session_id, "%Y%m%d_%H%M%S")
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return session_id


def get_session_preview(session_id: str) -> str:
    """
    获取会话的预览文本（第一条用户消息的前 40 个字符）

    用于在历史会话列表中展示会话内容的简要摘要。

    参数:
        session_id: 会话 ID

    返回:
        预览文本，首条用户消息截取前 40 字符加 "..."，无用户消息则返回空字符串
    """
    file_path = os.path.join("./chat_history", session_id)
    try:
        with open(file_path, "r", encoding='utf-8') as f:
            messages = json.load(f)
        # 找到第一条人类消息作为预览
        for msg in messages:
            if msg.get("type") == "human":
                content = msg["data"]["content"]
                return content[:40] + "..." if len(content) > 40 else content
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass
    return ""


# ============================================================================
# 会话管理函数
# ============================================================================

def list_session() -> list[str]:
    """
    列出所有历史会话 ID

    遍历 chat_history 目录，返回所有文件名（即会话 ID）。

    返回:
        会话 ID 列表，按文件系统顺序排列。目录不存在时返回空列表。
    """
    chat_dir = Path("./chat_history")
    if not chat_dir.exists():
        return []
    return [f.name for f in chat_dir.iterdir() if f.is_file()]


def load_session_into_state(session_id: str):
    """
    将历史会话加载到当前 Streamlit 会话状态中

    从文件读取历史消息 → 转换为 UI 需要的格式 → 写入 st.session_state。
    加载后页面会自动刷新，显示历史对话内容。

    参数:
        session_id: 要加载的会话 ID
    """
    st.session_state["session_id"] = session_id
    history = get_history(session_id)
    loaded = []
    for msg in history.messages:
        role = "user" if msg.type == "human" else "assistant"
        loaded.append({"role": role, "content": msg.content})

    if loaded:
        st.session_state["message"] = loaded
    else:
        # 空会话：显示默认欢迎消息
        st.session_state["message"] = [
            {"role": "assistant", "content": "你好，有什么可以帮您"}
        ]


# ============================================================================
# 初始化 Streamlit 会话状态
# ============================================================================

# 每个用户的会话状态在 st.session_state 中维护，Streamlit 自动按用户隔离

if "session_id" not in st.session_state:
    # 首次访问：生成新的会话 ID
    st.session_state["session_id"] = now_session_id()

if "message" not in st.session_state:
    # 初始化欢迎消息
    st.session_state["message"] = [
        {"role": "assistant", "content": "你好，有什么可以帮您"}
    ]

if "knowledge_service" not in st.session_state:
    # 知识库服务（全局单例，所有页面共享）
    st.session_state["knowledge_service"] = KnowledgeBaseService()

if "rag" not in st.session_state:
    # RAG 问答服务（全局单例，所有页面共享）
    st.session_state["rag"] = RagService()

# LangChain 所需的会话配置（用于 RunnableWithMessageHistory 识别会话）
session_config = {
    "configurable": {
        "session_id": st.session_state["session_id"],
    }
}


# ============================================================================
# 侧边栏：导航、会话管理
# ============================================================================

with st.sidebar:
    st.title("智能助手")
    st.divider()

    # 页面导航：知识库管理 / 智能问答
    page = st.radio(
        "导航",
        ["知识库管理", "智能问答"],
        label_visibility="collapsed",
    )
    st.divider()

    # 仅在智能问答页面显示会话管理功能
    if page == "智能问答":
        # 新建对话按钮：生成新会话 ID，重置消息为欢迎语
        if st.button("新建对话", use_container_width=True):
            new_id = now_session_id()
            st.session_state["session_id"] = new_id
            st.session_state["message"] = [
                {"role": "assistant", "content": "你好，有什么可以帮您"}
            ]
            st.rerun()

        st.divider()

        # 历史会话面板（可折叠）
        with st.expander("历史会话", expanded=False):
            sessions = list_session()
            now_id = st.session_state["session_id"]

            if not sessions:
                st.caption("暂无会话记录")
            else:
                # 构建选项列表，当前会话标记 📍，其他标记 📄
                options = []
                options_map = {}
                for sessionid in sessions:
                    is_now = (sessionid == now_id)
                    prefix = "📍" if is_now else "📄"
                    label = f"{prefix} {format_session_label(sessionid)}"
                    preview = get_session_preview(sessionid)
                    if preview:
                        label += f"  — {preview}"
                    options.append(label)
                    options_map[label] = sessionid

                # 下拉选择框
                selected_label = st.selectbox(
                    "选择要加载的会话",
                    options,
                    label_visibility="collapsed",
                    key="history_selectbox",
                )

                # 加载选中会话按钮
                if st.button("加载选中会话", use_container_width=True):
                    target_id = options_map.get(selected_label)
                    if target_id:
                        load_session_into_state(target_id)
                        st.rerun()

    st.divider()
    # 侧边栏底部：显示当前会话信息
    st.caption(f"当前会话：{format_session_label(st.session_state['session_id'])}")


# ============================================================================
# 主页面区域：根据导航选择渲染不同页面
# ============================================================================

if page == "知识库管理":
    st.title("知识库管理")
    st.divider()
    # 渲染文件上传组件
    render_file_uploader(st.session_state["knowledge_service"], key_suffix="main")

elif page == "智能问答":
    st.title("智能问答")
    st.divider()
    # 渲染问答聊天界面
    render_qa(st.session_state["rag"], session_config, key_suffix="main")