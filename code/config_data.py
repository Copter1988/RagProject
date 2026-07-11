# ============================================================================
# config_data.py — 全局配置文件
# 集中管理所有可调参数，方便统一修改和维护
# ============================================================================

# MD5 去重记录文件路径
# 用于存储已上传文件的 MD5 哈希值，避免重复入库
md5_path="storage/md5_text"

# ChromaDB 向量数据库配置
# persist_directory: 向量数据持久化存储目录
# collection_name: 向量集合名称（同一集合内的文档可被一起检索）
persist_directory="storage/chroma_db"
collection_name="Rag"

# 文本分割器参数
# chunk_size: 每个文本块的字符数上限
# chunk_overlap: 相邻文本块之间的重叠字符数（保留上下文连续性）
# separators: 分割符优先级列表，按顺序尝试分割
# max_spliter_char_number: 触发分割的最小字符数（小于此值不分割，整段入库）
chunk_size=1024
chunk_overlap=100
separators=["\n\n","\n",".","!","?","。","！","？"," "]
max_spliter_char_number=1000

# 语义检索配置
# retrieval_top_k: 检索时返回的最相关文档片段数量
retrieval_top_k=1

# 模型配置（阿里云 DashScope / 百炼平台）
# embedding_model_name: 文本向量化模型（将文本转为向量）
# chat_model_name: 对话生成模型（基于检索结果生成回答）
embedding_model_name="text-embedding-v4"
chat_model_name="qwen-plus"