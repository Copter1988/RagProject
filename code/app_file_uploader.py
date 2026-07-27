import ssl, certifi
from io import BytesIO

_original_create_default_context = ssl.create_default_context


def _patched_create_default_context(*args, **kwargs):
    if 'cafile' not in kwargs and 'cadata' not in kwargs and 'capath' not in kwargs:
        kwargs['cafile'] = certifi.where()
    return _original_create_default_context(*args, **kwargs)


ssl.create_default_context = _patched_create_default_context

import time
import streamlit as st
from knowledge_base import KnowledgeBaseService
from document_parser import DocumentParser


def render_file_uploader(knowledge_service: KnowledgeBaseService, key_suffix: str = ""):
    """渲染文件上传界面，支持 TXT / PDF / DOCX"""
    uploaded_file = st.file_uploader(
        "请上传文件",
        type=["txt", "pdf", "docx"],
        accept_multiple_files=False,
        key=f"knowledge_file_uploader_{key_suffix}",
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name
        file_size = uploaded_file.size / 1024.0

        st.subheader(f"文件名：{file_name}")
        st.write(f"格式：{uploaded_file.type} | 大小：{file_size:.1f} KB")

        with st.spinner("文件解析中..."):
            time.sleep(0.5)
            try:
                file_bytes = uploaded_file.getvalue()
                text = DocumentParser.parse(file_bytes, file_name)
            except Exception as e:
                st.error(f"文件解析失败：{e}")
                return

        with st.spinner("文件上传中..."):
            time.sleep(0.5)
            result = knowledge_service.upload_by_str(text, file_name)
            st.write(result)
