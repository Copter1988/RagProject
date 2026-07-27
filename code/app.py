# SSL 证书补丁：用 certifi CA bundle 替换 Windows 默认证书存储
import ssl
import certifi

_original_create_default_context = ssl.create_default_context


def _patched_create_default_context(*args, **kwargs):
    if 'cafile' not in kwargs and 'cadata' not in kwargs and 'capath' not in kwargs:
        kwargs['cafile'] = certifi.where()
    return _original_create_default_context(*args, **kwargs)


ssl.create_default_context = _patched_create_default_context

from datetime import datetime
import json
import os
import time
from pathlib import Path

import streamlit as st
from knowledge_base import KnowledgeBaseService
from rag import RagService
import config_data as config
from chat_history_store import get_history,list_sessions,get_session_preview
from app_file_uploader import render_file_uploader
from app_qa import render_qa

st.set_page_config(page_title="智能知识库系统", page_icon="📚", layout="wide")


# ---- 会话工具函数 ----

def now_session_id() -> str:
    """生成新会话 ID，格式 YYYYMMDD_HHMMSS"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_session_label(session_id: str) -> str:
    """将会话 ID 转为可读日期标签"""
    try:
        dt = datetime.strptime(session_id, "%Y%m%d_%H%M%S")
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return session_id


# ---- 会话管理 ----

def list_session() -> list[str]:
    """列出 chat_history 目录下所有会话 ID"""
    return list_sessions()


def load_session_into_state(session_id: str):
    """从文件加载历史会话到 st.session_state"""
    st.session_state["session_id"] = session_id
    history = get_history(session_id)
    loaded = []
    for msg in history.messages:
        role = "user" if msg.type == "human" else "assistant"
        loaded.append({"role": role, "content": msg.content})

    if loaded:
        st.session_state["message"] = loaded
    else:
        st.session_state["message"] = [
            {"role": "assistant", "content": "你好，有什么可以帮您"}
        ]


# ---- 初始化会话状态 ----

if "session_id" not in st.session_state:
    st.session_state["session_id"] = now_session_id()

if "message" not in st.session_state:
    st.session_state["message"] = [
        {"role": "assistant", "content": "你好，有什么可以帮您"}
    ]

if "knowledge_service" not in st.session_state:
    st.session_state["knowledge_service"] = KnowledgeBaseService()

if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()
session_config = {
    "configurable": {
        "session_id": st.session_state["session_id"],
    }
}


# ---- 侧边栏 ----

with st.sidebar:
    st.title("智能助手")
    st.divider()

    page = st.radio(
        "导航",
        ["知识库管理", "智能问答"],
        label_visibility="collapsed",
    )
    st.divider()

    if page == "智能问答":
        if st.button("新建对话", use_container_width=True):
            new_id = now_session_id()
            st.session_state["session_id"] = new_id
            st.session_state["message"] = [
                {"role": "assistant", "content": "你好，有什么可以帮您"}
            ]
            st.rerun()

        st.divider()

        with st.expander("历史会话", expanded=False):
            sessions = list_session()
            now_id = st.session_state["session_id"]

            if not sessions:
                st.caption("暂无会话记录")
            else:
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

                selected_label = st.selectbox(
                    "选择要加载的会话",
                    options,
                    label_visibility="collapsed",
                    key="history_selectbox",
                )

                if st.button("加载选中会话", use_container_width=True):
                    target_id = options_map.get(selected_label)
                    if target_id:
                        load_session_into_state(target_id)
                        st.rerun()

    st.divider()
    st.caption(f"当前会话：{format_session_label(st.session_state['session_id'])}")


# ---- 主页面 ----

if page == "知识库管理":
    st.title("知识库管理")
    st.divider()
    render_file_uploader(st.session_state["knowledge_service"], key_suffix="main")

elif page == "智能问答":
    st.title("智能问答")
    st.divider()
    render_qa(st.session_state["rag"], session_config, key_suffix="main")