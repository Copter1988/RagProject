# ============================================================================
# vector_store.py — 向量数据库服务
# 封装 ChromaDB，提供统一的向量存储与检索接口
# ============================================================================

from langchain_chroma import Chroma

import config_data as config

class VectorStoreService(object):
    """
    向量数据库服务类
    负责连接 ChromaDB 向量数据库，并提供检索器供 RAG 链调用
    """

    def __init__(self, embedding):
        """
        初始化向量数据库服务

        参数:
            embedding: Embedding 模型实例（如 DashScopeEmbeddings），
                      用于将用户查询转换为向量以进行语义相似度搜索
        """
        self.embedding = embedding
        # 连接已有的 ChromaDB 向量数据库（只读模式，不创建新数据）
        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory
        )

    def get_retriever(self):
        """
        获取检索器实例

        返回:
            ChromaDB 检索器，调用方可通过它执行语义相似度搜索。
            search_kwargs={"k": top_k} 指定每次检索返回的文档数。
        """
        return self.vector_store.as_retriever(search_kwargs={"k": config.retrieval_top_k})