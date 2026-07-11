# ============================================================================
# app_file_uploader.py — 知识库文件上传页面
# 提供文件上传 UI，调用 KnowledgeBaseService 完成文档入库
# ============================================================================

# ---------------------------------------------------------------------------
# SSL 证书补丁（同 app.py，确保独立运行时 HTTPS 也正常工作）
# ---------------------------------------------------------------------------
import ssl, certifi

_original_create_default_context = ssl.create_default_context


def _patched_create_default_context(*args, **kwargs):
    """始终使用 certifi 的 CA bundle"""
    if 'cafile' not in kwargs and 'cadata' not in kwargs and 'capath' not in kwargs:
        kwargs['cafile'] = certifi.where()
    return _original_create_default_context(*args, **kwargs)


ssl.create_default_context = _patched_create_default_context
# ---------------------------------------------------------------------------

import time
import streamlit as st
from knowledge_base import KnowledgeBaseService


def render_file_uploader(knowledge_service: KnowledgeBaseService, key_suffix: str = ""):
    """
    渲染文件上传界面

    功能:
    1. 提供 .txt 文件上传组件
    2. 显示文件信息（名称、格式、大小）
    3. 调用 KnowledgeBaseService 将内容存入向量数据库

    参数:
        knowledge_service: 知识库服务实例
        key_suffix: Streamlit 组件的唯一 key 后缀
    """
    # ---- 文件上传组件 ----
    # 限制只能上传 .txt 纯文本文件
    uploader_file = st.file_uploader(
        "请上传文件",
        type=["txt"],
        accept_multiple_files=False,   # 单文件上传
        key=f"knowledge_file_uploader_{key_suffix}"
    )

    if uploader_file is not None:
        # ---- 显示文件基本信息 ----
        file_name = uploader_file.name
        file_type = uploader_file.type
        file_size = uploader_file.size / 1024   # 字节转 KB

        st.subheader(f"文件名：{file_name}")
        st.write(f"格式：{file_type} | 大小：{file_size:.1f} KB")

        # ---- 读取文件内容 ----
        # Streamlit 的 UploadedFile 对象直接提供字节数据
        text = uploader_file.getvalue().decode("utf-8")

        # ---- 上传到知识库 ----
        with st.spinner("文件上传中..."):
            time.sleep(1)  # 给用户短暂的视觉反馈
            result = knowledge_service.upload_by_str(text, file_name)
            st.write(result)  # 显示上传结果: [成功] 或 [跳过]