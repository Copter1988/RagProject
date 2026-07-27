from datetime import datetime
import hashlib

from dotenv import load_dotenv

load_dotenv()
import os

import config_data as config
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---- 文档类型自动推断 ----

DOC_TYPE_KEYWORDS = {
    "技术": "技术文档",
    "操作": "操作手册",
    "项目": "项目总结",
    "标准": "标准规范",
    "培训": "培训资料",
    "会议": "会议纪要",
    "设计": "设计文档",
    "测试": "测试报告",
    "工艺": "工艺文件",
    "故障": "故障处理",
}


def infer_doc_type(filename: str) -> str:
    """根据文件名中的关键词自动推断文档类型（优化十二）"""
    for keyword, dtype in DOC_TYPE_KEYWORDS.items():
        if keyword in filename:
            return dtype
    return "通用文档"


# ---- MD5 去重 ----

def check_md5(md5_str: str) -> bool:
    """检查 MD5 是否已存在，避免重复入库"""
    if not os.path.exists(config.md5_path):
        open(config.md5_path, 'w', encoding='utf-8').close()
    else:
        with open(config.md5_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip() == md5_str:
                    return True
    return False


def save_md5(md5_str: str):
    """将 MD5 追加写入去重记录文件"""
    with open(config.md5_path, 'a', encoding='utf-8') as f:
        f.write(md5_str + "\n")


def get_string_md5(input_str: str, encoding='utf-8') -> str:
    """计算字符串的 MD5 哈希值"""
    str_bytes = input_str.encode(encoding=encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    return md5_obj.hexdigest()


# ---- 知识库服务 ----

class KnowledgeBaseService(object):
    """知识库管理：文档上传、MD5 去重、文本分割、向量化入库"""

    def __init__(self):
        """初始化：连接向量数据库、创建文本分割器"""
        os.makedirs(config.persist_directory, exist_ok=True)
        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(model=config.embedding_model_name),
            persist_directory=config.persist_directory,
            collection_metadata=config.collection_metadata,
        )

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def upload_by_str(self, data: str, filename: str, doc_type: str | None = None):
        """
        上传文本到知识库，返回状态如 "[成功]" 或 "[跳过]"。

        参数:
            data: 文本内容
            filename: 原始文件名
            doc_type: 文档类型，为 None 时自动推断

        优化十二：每个 chunk 的 metadata 包含 doc_type、chunk_index、
        total_chunks、chunk_label、char_count 等增强字段。
        """
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "[跳过]：内容已存在\n"

        # 自动推断文档类型
        if doc_type is None:
            doc_type = infer_doc_type(filename)

        # 文本分割
        if len(data) > config.max_spliter_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        total_chunks = len(knowledge_chunks)
        create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 为每个 chunk 构建增强元数据
        metadatas: list[dict] = []
        for i, chunk in enumerate(knowledge_chunks):
            meta = {
                # 原有字段
                "source": filename,
                "create_time": create_time,
                "operator": "user",
                # 优化十二：增强字段
                "doc_type": doc_type,
                "chunk_index": i,
                "total_chunks": total_chunks,
                "chunk_label": f"{i + 1}/{total_chunks}",
                "char_count": len(chunk),
            }
            metadatas.append(meta)

        self.chroma.add_texts(knowledge_chunks, metadatas=metadatas)
        save_md5(md5_hex)
        return f"[成功] 内容已入库（共 {total_chunks} 个片段，类型：{doc_type}）\n"
