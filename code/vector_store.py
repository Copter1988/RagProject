"""
向量数据库服务 — ChromaDB 语义检索 + BM25 关键词检索混合（优化二 + 优化三）

提供三种检索方式：
1. 纯向量语义检索（带分数）
2. BM25 关键词检索（精确匹配型号、牌号等）
3. RRF 混合检索（融合两者优势）
"""

from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document

import config_data as config


class VectorStoreService(object):
    """向量数据库服务：连接 ChromaDB，提供语义检索器 + BM25 混合检索"""

    def __init__(self, embedding):
        """初始化：接收 Embedding 模型实例，连接 ChromaDB"""
        self.embedding = embedding
        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
            collection_metadata=config.collection_metadata,
        )
        # BM25 索引（延迟构建）
        self._bm25 = None
        self._bm25_docs: list[Document] = []
        self._bm25_disabled = False

    # ---- 基础检索 ----

    def get_retriever(self):
        """返回 ChromaDB 检索器（不带分数，供 debug_chain 等使用）"""
        return self.vector_store.as_retriever(
            search_kwargs={
                "k": config.retrieval_top_k,
                "score_threshold": 0.5,
            }
        )

    def search_with_scores(
        self, query: str, k: int = None
    ) -> List[Tuple[Document, float]]:
        """
        带相似度分数的向量语义检索。

        参数:
            query: 检索查询文本
            k: 返回文档数量，默认使用配置值

        返回:
            [(Document, score), ...]，score 为余弦距离（越小越相似）
        """
        k = k or config.retrieval_top_k
        return self.vector_store.similarity_search_with_score(query, k=k)

    # ---- BM25 关键词检索（优化三）----

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """中文分词（jieba）+ 英文按空格分割；缺包时退化为字符级切分"""
        try:
            import jieba
            tokens = jieba.lcut(text)
        except ImportError:
            # 无 jieba 时退化为简单按空格/标点切分
            import re
            tokens = re.findall(r'[一-鿿]+|[a-zA-Z0-9]+', text)
        return [t.strip() for t in tokens if t.strip()]

    def _load_all_docs(self) -> list[Document]:
        """从 ChromaDB 读取全部已存储文档（用于构建 BM25 索引）"""
        collection = self.vector_store._collection
        result = collection.get(include=["documents", "metadatas"])
        docs = []
        if result["documents"]:
            for i, content in enumerate(result["documents"]):
                meta = result["metadatas"][i] if result["metadatas"] else {}
                docs.append(Document(page_content=content, metadata=meta))
        return docs

    def _ensure_bm25_index(self):
        """确保 BM25 索引已构建（延迟加载，首次调用时从 ChromaDB 读取并构建）

        缺包时标记 _bm25_disabled 并静默跳过，上游降级为纯向量检索。
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            self._bm25 = None
            self._bm25_docs = []
            self._bm25_disabled = True
            return

        # 检查是否需要重新构建（文档数变化时自动重建）
        current_docs = self._load_all_docs()
        if self._bm25 is not None and len(current_docs) == len(self._bm25_docs):
            return  # 索引仍然有效

        self._bm25_docs = current_docs
        if not current_docs:
            self._bm25 = None
            return

        # 对所有文档内容做分词
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in current_docs]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def bm25_search(
        self, query: str, k: int = None
    ) -> List[Tuple[Document, float]]:
        """
        BM25 关键词检索。

        返回:
            [(Document, score), ...]，score 为 BM25 分数（越高越相关）
        """
        k = k or config.retrieval_top_k
        self._ensure_bm25_index()

        if self._bm25_disabled or self._bm25 is None or not self._bm25_docs:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # 按分数降序排列，取 top-k
        ranked = sorted(
            zip(self._bm25_docs, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]

    # ---- RRF 混合检索（优化三）----

    def hybrid_search(
        self,
        query: str,
        k: int = None,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ) -> list[Document]:
        """
        RRF（倒数排名融合）混合检索。

        同时执行向量检索和 BM25 检索，用 RRF 算法融合排序，
        兼顾语义相似性和关键词精确匹配。

        参数:
            query: 检索查询文本
            k: 最终返回文档数量
            alpha: 向量检索权重（0~1，越大越偏向语义检索）
            rrf_k: RRF 平滑常数（默认 60）

        返回:
            去重、融合排序后的 Document 列表
        """
        final_k = k or config.retrieval_final_k
        fetch_k = final_k * 2  # 两种检索各取多一些候选

        # 并行执行两种检索（实际是顺序，但逻辑独立）
        vector_results = self.search_with_scores(query, k=fetch_k)
        bm25_results = self.bm25_search(query, k=fetch_k)

        # RRF 融合：对每个文档计算融合分数
        # score(d) = alpha / (k + vec_rank) + (1-alpha) / (k + bm25_rank)
        rrf_scores: dict[str, tuple[Document, float]] = {}

        for rank, (doc, _) in enumerate(vector_results, 1):
            doc_id = doc.page_content[:100]  # 用前 100 字符作为去重键
            rrf = alpha / (rrf_k + rank)
            rrf_scores[doc_id] = (doc, rrf)

        for rank, (doc, _) in enumerate(bm25_results, 1):
            doc_id = doc.page_content[:100]
            rrf = (1 - alpha) / (rrf_k + rank)
            if doc_id in rrf_scores:
                # 已在向量结果中：累加分数
                prev_doc, prev_score = rrf_scores[doc_id]
                rrf_scores[doc_id] = (prev_doc, prev_score + rrf)
            else:
                rrf_scores[doc_id] = (doc, rrf)

        # 按 RRF 分数降序取 top-k
        ranked = sorted(rrf_scores.values(), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:final_k]]

    def refresh_bm25(self):
        """强制重建 BM25 索引（知识库更新后调用）"""
        self._bm25 = None
        self._bm25_docs = []
        self._ensure_bm25_index()
