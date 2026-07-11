# ============================================================================
# app_qa.py — 智能问答页面
# 渲染聊天界面，处理用户输入，流式展示 AI 回答
# ============================================================================

import streamlit as st
from rag import RagService
import config_data as config
from file_history_store import get_history


def render_qa(rag_service: RagService, session_config: dict, key_suffix: str = ""):
    """
    渲染智能问答聊天页面

    功能:
    1. 展示历史聊天记录
    2. 接收用户输入
    3. 调用 RAG 链流式生成回答
    4. 将新消息追加到会话状态

    参数:
        rag_service: RAG 服务实例（包含已构建的 LangChain 链）
        session_config: LangChain 会话配置（含 session_id）
        key_suffix: Streamlit 组件的唯一 key 后缀（避免多实例冲突）
    """

    # ---- 步骤1: 渲染历史消息 ----
    for message in st.session_state["message"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # ---- 步骤2: 聊天输入框 ----
    prompt = st.chat_input(key=f"qa_chat_input_{key_suffix}")

    if prompt:
        # ---- 步骤3: 显示用户消息 ----
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state["message"].append({"role": "user", "content": prompt})

        # ---- 步骤4: 调用 RAG 链流式生成回答 ----
        ans_list = []  # 收集流式输出的所有片段
        with st.spinner("AI思考中..."):
            # stream() 返回一个生成器，逐 token 产出回答文本
            ans_stream = rag_service.chain.stream({"input": prompt}, session_config)

            # 包装生成器：边收集边产出（write_stream 需要生成器参数）
            def capture(generator, cache_list):
                for chunk in generator:
                    cache_list.append(chunk)   # 缓存片段用于后续保存
                    yield chunk                 # 实时产出给前端

            # 流式写入 AI 回答（打字机效果）
            with st.chat_message("assistant"):
                st.write_stream(capture(ans_stream, ans_list))

        # ---- 步骤5: 将完整回答保存到会话历史 ----
        st.session_state["message"].append(
            {"role": "assistant", "content": "".join(ans_list)}
        )