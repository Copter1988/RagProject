# 全局配置文件

# MD5 去重记录文件路径
md5_path="storage/md5_text"

# ChromaDB 向量数据库配置
persist_directory="storage/chroma_db"
collection_name="Rag"
collection_metadata={"hnsw:space":"cosine"}

# 文本分割器参数
chunk_size=1024
chunk_overlap=100
separators=["\n\n","\n",".","!","?","。","！","？"," "]
max_spliter_char_number=1000

# 语义检索配置
retrieval_top_k = 4
retrieval_final_k = 3
retrieval_score_threshold = 0.3

# 混合检索配置（优化三：向量 + BM25）
use_hybrid_search = False  # True = 混合检索（RRF 融合）, False = 纯向量（需 rank_bm25 + jieba）
hybrid_alpha = 0.5         # 向量检索权重（0~1），越大越偏向语义

# 模型配置（阿里云 DashScope / 百炼平台）
embedding_model_name="text-embedding-v4"
chat_model_name="qwen3.7-flash"

#token管理
max_context_tokens=28000    
max_history_tokens=8000     #历史消息
max_retrieval_tokens=12000  #检索文档

#sqlite存储路径
db_path="storage/chat_history.db"