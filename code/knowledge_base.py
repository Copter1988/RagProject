# ============================================================================
# knowledge_base.py — 知识库服务
# 负责文档上传、MD5 去重、文本分割、向量化入库
# ============================================================================

from datetime import datetime
import hashlib

from dotenv import load_dotenv
load_dotenv()                # 加载 .env 中的环境变量（API Key 等）
import os

import config_data as config
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def check_md5(md5_str: str):
    """
    检查 MD5 哈希值是否已存在于去重记录中

    通过逐行读取 MD5 记录文件来判断当前内容是否已上传过，
    避免相同文档重复入库。

    参数:
        md5_str: 待检查的 MD5 哈希字符串

    返回:
        True: 已存在（应跳过上传）
        False: 不存在（可继续上传）
    """
    if not os.path.exists(config.md5_path):
        # 记录文件不存在则创建空文件
        open(config.md5_path, 'w', encoding='utf-8').close()
    else:
        with open(config.md5_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line == md5_str:
                    return True
    return False


def save_md5(md5_str: str):
    """
    将 MD5 哈希值追加写入去重记录文件

    参数:
        md5_str: 已上传文档的 MD5 哈希字符串
    """
    with open(config.md5_path, 'a', encoding='utf-8') as f:
        f.write(md5_str + "\n")


def get_string_md5(input_str: str, encoding='utf-8'):
    """
    计算字符串的 MD5 哈希值

    参数:
        input_str: 待计算的字符串（文档全文）
        encoding: 字符编码，默认 utf-8

    返回:
        32 位十六进制 MD5 哈希字符串
    """
    str_bytes = input_str.encode(encoding=encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    md5_hex = md5_obj.hexdigest()
    return md5_hex


class KnowledgeBaseService(object):
    """
    知识库管理服务类

    核心功能:
    1. 文档上传与 MD5 去重
    2. 文本分割（递归字符分割，保持语义完整性）
    3. 向量化并存入 ChromaDB
    """

    def __init__(self):
        """初始化知识库服务：连接向量数据库、创建文本分割器"""
        # 确保持久化目录存在
        os.makedirs(config.persist_directory, exist_ok=True)

        # 初始化 ChromaDB 连接（向已有集合添加数据）
        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(model=config.embedding_model_name),
            persist_directory=config.persist_directory,
        )

        # 初始化递归文本分割器
        # 按分隔符优先级递归分割，优先在自然断点处分割，保证语义完整性
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len
        )

    def upload_by_str(self, data: str, filename: str):
        """
        将文本内容上传到知识库

        处理流程:
        1. 计算 MD5 → 检查是否已上传（去重）
        2. 判断文本长度 → 超过阈值则分割，否则整段入库
        3. 添加元数据（来源、时间、操作者）
        4. 调用 ChromaDB 进行向量化并存储

        参数:
            data: 文档的完整文本内容
            filename: 原始文件名（用于元数据记录）

        返回:
            状态信息字符串: "[成功]" 或 "[跳过]"
        """
        # 步骤1: 计算 MD5 并去重
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "[跳过]：内容已传入\n"

        # 步骤2: 超过阈值时进行文本分割
        if len(data) > config.max_spliter_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]   # 短文本直接整段入库

        # 步骤3: 构造元数据
        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "user",
        }

        # 步骤4: 向量化并存入 ChromaDB
        # 每个文本块都附带相同的元数据，方便溯源
        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks],
        )

        # 步骤5: 记录 MD5，防止重复上传
        save_md5(md5_hex)
        return "[成功]内容传入成功"