import streamlit as st
from rag import RagService
import config_data as config
from chat_history_store import get_history
from langchain_core.messages import HumanMessage,AIMessage


def render_qa(rag_service: RagService, session_config: dict, key_suffix: str = ""):
    """渲染智能问答聊天界面：历史消息 + 用户输入 + RAG 流式回答"""

    for message in st.session_state["message"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    prompt = st.chat_input(key=f"qa_chat_input_{key_suffix}")

    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state["message"].append({"role": "user", "content": prompt})

        ans_list = []
        with st.spinner("AI思考中..."):
            ans_stream = rag_service.chain.stream({"input": prompt}, session_config)

            def capture(generator, cache_list):
                for chunk in generator:
                    cache_list.append(chunk)
                    yield chunk

            with st.chat_message("assistant"):
                st.write_stream(capture(ans_stream, ans_list))

        st.session_state["message"].append(
            {"role": "assistant", "content": "".join(ans_list)}
        )

        #查看检索来源
        history_messages=[]
        for msg in st.session_state["message"][:-2]:
            if msg["role"]=="user":
                history_messages.append(HumanMessage(content=msg["content"]))
            else:history_messages.append(AIMessage(content=msg["content"]))

        with st.expander("🔍 查看检索来源", expanded=False):
            retrieval_result = rag_service.debug_chain.invoke(
                {"input": prompt, "history": history_messages},
                session_config,
            )
            st.text("📝 检索查询：")
            st.code(retrieval_result["search_query"], language=None)
            st.text("📚 检索结果：")
            st.code(retrieval_result["context"], language=None)