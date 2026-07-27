from typing import List
from operator import itemgetter
import hashlib
import os

import dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnableWithMessageHistory,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder,FewShotChatMessagePromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings

from dashscope import TextReRank

from vector_store import VectorStoreService
from chat_history_store import get_history
import config_data as config
from examples import examples
from prompt import get_prompt_for_type,ANTI_HALLUCINATION_RULES
from question_classify import QuestionClassifier
from history_compression import compress_history

# 将 DashScope API 密钥映射到 OpenAI 兼容接口
dotenv.load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")
os.environ["OPENAI_BASE_URL"] = os.getenv("DASHSCOPE_BASE_URL")
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL")

if not api_key:
    raise ValueError(
        "未检测到 DASHSCOPE_API_KEY，请在 code/.env 文件中配置或设置系统环境变量"
    )


example_prompt=ChatPromptTemplate.from_messages([
    ("user","{input}"),
    ("assistant","{output}"),
])
few_shot_prompt=FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# ---- 查询改写缓存（优化九）----

class QueryRewriteCache:
    """LRU-like 内存缓存：避免相同 (query, history) 重复调用 LLM 改写

    缓存键基于查询文本 + 最近 6 条历史消息内容的 MD5 哈希。
    """

    def __init__(self, max_size: int = 100):
        self._cache: dict[str, str] = {}
        self._max_size = max_size

    @staticmethod
    def _make_key(query: str, history: list) -> str:
        """生成缓存键：query + MD5(最近6条历史)"""
        history_text = "".join(
            [m.content for m in history[-6:]]
        )
        history_hash = hashlib.md5(history_text.encode()).hexdigest()
        return f"{query}||{history_hash}"

    def get(self, query: str, history: list) -> str | None:
        return self._cache.get(self._make_key(query, history))

    def set(self, query: str, history: list, rewritten: str):
        key = self._make_key(query, history)
        # 简单 LRU：超出容量时删除最早项
        if len(self._cache) >= self._max_size:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[key] = rewritten

class RagService:
    """
    RAG 智能问答服务类

    核心流程:
    用户输入 → 向量检索（从知识库找相关文档）
            → 拼接 Prompt（系统提示 + 检索结果 + 历史消息 + 用户问题）
            → LLM 生成回答 → 流式返回

    使用 LangChain 的 LCEL（LangChain Expression Language）构建链式处理管道。
    """
    
    def __init__(self):
        """初始化 RAG 服务：创建向量检索器、Prompt 模板、LLM、处理链"""
        # 1. 初始化向量检索服务（Embedding 模型用于将查询转为向量）
        self.vector_service = VectorStoreService(
            DashScopeEmbeddings(model=config.embedding_model_name)
        )

        # 2. 构建 ChatPrompt 模板
        #    system: 定义助手角色和行为（基于参考资料回答，给出来源）
        #    history: 占位符，运行时填入历史对话消息
        #    human: 用户当前问题
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """你是一个基于知识库的专业助手。请按以下步骤思考：

            **第一步：分析问题**
            - 识别用户问题的核心意图
            - 判断问题类型（技术参数查询 / 操作步骤说明 / 故障诊断 / 标准规范 / 对比分析）

            **第二步：提取相关信息**
            - 从参考资料中找出与问题直接相关的段落
            - 标注每个信息的来源文档

            **第三步：组织回答**
            - 先给出核心结论（一句话概括）
            - 再用分点列表展开详细说明
            - 最后标注信息来源

            **规则：**
            1. 仅根据下方参考资料回答问题，不要使用你自己的知识
            2. 如果参考资料不足以回答问题，直接说"根据现有资料，暂时无法回答此问题"，不要编造
            3. 回答尽量简明扼要，逻辑清晰
            4. 涉及多个并列信息（如参数列表、部件清单、步骤说明）时，使用有序列表分点列出
            5. 回答格式参考示例，必须包含核心结论、详细说明、信息来源和完整元数据四个部分

            参考资料：
            {context}"""),
            few_shot_prompt,
            MessagesPlaceholder("history"),
            ("human", "请回答用户问题：{input}")
        ])

        # 3. 初始化大语言模型（通过 OpenAI 兼容接口调用 DashScope Qwen-Plus）
        self.chat_model = ChatOpenAI(model=config.chat_model_name)

        # 4. 问题分类器
        self.classifier=QuestionClassifier(self.chat_model)

        # 5. 查询改写缓存
        self.rewrite_cache = QueryRewriteCache(max_size=100)

        # 6. 构建 RAG 处理链
        self.chain = self.build_chain()
        self.debug_chain=self.build_debug_chain()

    def expand_query(self, original_query: str) -> List[str]:
        """查询扩展：生成多个查询变体提高命中率"""
        prompt = f"""将以下问题改写为3个不同的检索查询，每个从不同角度表述：
原始问题：{original_query}

- 查询1：保持原意，去掉冗余词
- 查询2：用同义词替换关键术语
- 查询3：将问题拆解为更基础的关键词组合

输出格式：每行一个查询
"""
        response = self.chat_model.invoke(prompt)
        queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
        return queries[:3]

    def _deduplicate(self, docs: List[Document]) -> List[Document]:
        """文档去重，基于内容前100字符"""
        seen = set()
        result = []
        for doc in docs:
            key = doc.page_content[:100]
            if key not in seen:
                seen.add(key)
                result.append(doc)
        return result

    # ---- 检索相关方法 ----

    def retrieve_and_filter(self, search_query: str) -> List[Document]:
        """检索并过滤：支持混合检索模式（RRF 融合）和纯向量模式

        流程（混合模式）：
        1. 调用 hybrid_search 获取 RRF 融合排序后的候选文档
        2. 在过滤后按 retrieve_score_threshold 做二次筛选

        流程（纯向量模式）：
        1. 初检取 top_k*2 篇
        2. 按分数阈值过滤
        3. 过滤后为空时降级取 Top-K
        """
        if config.use_hybrid_search:
            # 混合检索：RRF 融合后按阈值过滤
            candidates = self.vector_service.hybrid_search(
                search_query,
                k=config.retrieval_top_k * 2,
                alpha=config.hybrid_alpha,
            )
            if not candidates:
                return []

            # 混合检索返回的是纯文档列表（无分数），取 top-k 即可
            # 为避免质量过低的文档混入，仍做相似度过滤
            scored = self.vector_service.search_with_scores(
                search_query, k=config.retrieval_top_k * 2
            )
            score_map = {doc.page_content[:100]: score for doc, score in scored}

            filtered = [
                doc for doc in candidates
                if score_map.get(doc.page_content[:100], 1.0) <= config.retrieval_score_threshold
            ]
            if not filtered:
                filtered = candidates[:config.retrieval_final_k]
            return filtered

        # 纯向量检索模式
        candidates = self.vector_service.search_with_scores(
            search_query,
            k=config.retrieval_top_k * 2,
        )
        if not candidates:
            return []

        filtered = [
            doc for doc, score in candidates
            if score <= config.retrieval_score_threshold
        ]
        if not filtered:
            candidates.sort(key=lambda x: x[1])
            filtered = [
                doc for doc, _ in candidates[:config.retrieval_final_k]
            ]
        return filtered

    def retrieve_with_fallback(self, query: str) -> List[Document]:
        """三级检索降级：原始查询 → 查询扩展 → 返回空"""
        # 级别1：原始查询
        docs = self.retrieve_and_filter(query)
        if docs:
            return docs

        # 级别2：查询扩展
        all_docs: List[Document] = []
        for eq in self.expand_query(query):
            all_docs.extend(self.retrieve_and_filter(eq))
        all_docs = self._deduplicate(all_docs)
        if all_docs:
            return all_docs[:config.retrieval_final_k]

        # 级别3：明确无相关内容
        return []

    @staticmethod
    def rerank(query: str, docs: List[Document]) -> List[Document]:
        """对检索结果用 DashScope gte-rerank-v2 云端重排序

        相比本地 CrossEncoder 方案：
        - 无需下载 ~1.2GB 模型文件，零启动延迟
        - 与项目已有的 DashScope 技术栈统一
        - API 异常时降级为返回原始排序的前 N 篇
        """
        if len(docs) <= config.retrieval_final_k:
            return docs

        try:
            documents = [doc.page_content for doc in docs]
            response = TextReRank.call(
                model="gte-rerank-v2",
                query=query,
                documents=documents,
                top_n=config.retrieval_final_k,
                return_documents=False,
            )
            # response.output["results"] 按 relevance_score 降序排列
            ranked_indices = [item["index"] for item in response.output["results"]]
            return [docs[i] for i in ranked_indices]
        except Exception as e:
            import logging
            logging.warning(f"DashScope rerank 调用失败: {e}，降级为原始排序")
            return docs[:config.retrieval_final_k]

    @staticmethod
    def format_docs(docs: List[Document]) -> str:
        """将检索到的文档列表格式化为 Prompt 可用的文本（含增强元数据）"""
        if not docs:
            return "无相关资料"

        print(f"[检索调试] 检索到 {len(docs)} 篇文档")

        result = ""
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            # 优先展示关键元数据
            meta_lines = [
                f"  - 文档类型：{meta.get('doc_type', '未知')}",
                f"  - 来源文件：{meta.get('source', '未知')}",
                f"  - 片段位置：{meta.get('chunk_label', '?')}",
                f"  - 片段字符数：{meta.get('char_count', '?')}",
                f"  - 入库时间：{meta.get('create_time', '未知')}",
                f"  - 操作者：{meta.get('operator', '未知')}",
            ]
            # 追加其他非标准字段
            standard_keys = {
                "source", "create_time", "operator",
                "doc_type", "chunk_index", "total_chunks",
                "chunk_label", "char_count",
            }
            for key, value in meta.items():
                if key not in standard_keys:
                    meta_lines.append(f"  - {key}：{value}")

            result += (
                f"【文档{i}】\n"
                f"内容：{doc.page_content}\n"
                f"元数据：\n" + "\n".join(meta_lines) + "\n\n"
            )
        return result

    def rewrite_query(self, inputs: dict) -> dict:
        """根据对话历史，将用户问题改写为独立完整的检索查询

        优化九：
        - 首轮对话（无历史）直接使用原始 query，跳过 LLM 调用
        - 非首轮对话先查缓存，命中则跳过 LLM 调用
        - 缓存未命中才调用 LLM 改写，并写入缓存
        """
        history = inputs.get("history", [])
        current_input = inputs["input"]

        # 首轮对话：无需改写，直接返回（优化九：跳过改写）
        if not history:
            inputs["search_query"] = current_input
            return inputs

        # 先查缓存（优化九）
        cached = self.rewrite_cache.get(current_input, history)
        if cached is not None:
            inputs["search_query"] = cached
            return inputs

        # 缓存未命中：调用 LLM 改写
        history_lines = []
        for msg in history[-6:]:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            history_lines.append(f"{role}:{msg.content}")

        history_str = "\n".join(history_lines)

        rewrite_prompt = f"""根据对话历史，将用户问题改写为一个独立完整的检索查询语句。
        要求：
        - 将代词（如"它"、"这个"、"那种"）替换为具体内容
        - 补全省略的信息
        - 只输出改写后的查询，不要输出解释

        对话历史：
        {history_str}

        用户当前问题：{current_input}

        改写后的检索查询："""
        try:
            response = self.chat_model.invoke(rewrite_prompt)
            search_query = response.content.strip()
            if len(search_query) > 200:
                search_query = search_query[:200]
            # 写入缓存
            self.rewrite_cache.set(current_input, history, search_query)
        except Exception:
            search_query = current_input

        inputs["search_query"] = search_query
        return inputs

    def classify_and_select_prompt(self, inputs: dict) -> dict:
        """问题分类并选择对应的 Prompt 模板"""
        question = inputs["input"]
        classification = self.classifier.classify(question)

        if classification is None or classification.confidence < 0.6:
            question_type = None
            question_type_label = "通用问答"
        else:
            question_type = classification.question_type.value
            question_type_label = question_type

        prompt_text = get_prompt_for_type(question_type, question_type_label)
        return {
            "prompt_template": ChatPromptTemplate.from_messages([
                ("system", prompt_text),
                few_shot_prompt,
                MessagesPlaceholder("history"),
                ("human", "请回答用户问题:{input}\n\n(请在回答开头注明：🏷️ 问题分类：{question_type_label})"),
            ]),
            "question_type_label": question_type_label,
        }

    # ---- 链构建 ----

    def build_chain(self):
        """构建完整 RAG 处理链：历史压缩 → 查询改写 → (检索+重排 ∥ 问题分类) → LLM 生成

        检索和分类互不依赖，在 RunnableParallel 中并行执行，每道题省掉一次 LLM 调用等待时间。
        """
        chain = (
            RunnableLambda(lambda input: compress_history(self.chat_model, input))
            | RunnableLambda(self.rewrite_query)
            | RunnableParallel(
                # 检索分支：查询 → 向量检索 → 重排 → 格式化（纯 I/O + API，不依赖 LLM 分类结果）
                context=itemgetter("search_query")
                | RunnableLambda(
                    lambda q: self.rerank(q, self.retrieve_with_fallback(q))
                )
                | self.format_docs,
                # 分类分支：仅依赖原始问题，与检索并行执行（省掉一次串行 LLM 调用的等待时间）
                classification=itemgetter("input")
                | RunnableLambda(
                    lambda q: self.classify_and_select_prompt({"input": q})
                ),
                # 透传字段
                input=itemgetter("input"),
                history=itemgetter("history"),
            )
            | RunnableLambda(lambda inputs:
                inputs["classification"]["prompt_template"].format_messages(
                    context=inputs["context"],
                    input=inputs["input"],
                    history=inputs["history"],
                    question_type_label=inputs["classification"]["question_type_label"],
                )
            )
            | self.chat_model
            | StrOutputParser()
        )

        return RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def build_debug_chain(self):
        """构建调试链：仅执行检索+格式化，不调用 LLM，用于排查检索效果"""
        retriever = self.vector_service.get_retriever()
        return (
            RunnableLambda(self.rewrite_query)
            | RunnableParallel(
                context=itemgetter("search_query")
                |RunnableLambda(self.retrieve_and_filter)
                | self.format_docs,
                search_query=itemgetter("search_query"),
            )
        )

    def safe_invoke(self, inputs: dict, config: dict | None = None, debug: bool = False) -> str:
        """带异常处理的 RAG 调用（优化十：主链异常处理与友好降级）

        debug=True 时返回完整错误信息，供评估/调试使用。
        """
        import logging
        import traceback
        try:
            return self.chain.invoke(inputs, config or {})
        except TimeoutError:
            return "抱歉，请求超时。请稍后重试或尝试简化您的问题。"
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"RAG chain error: {e}\n{tb}")
            if debug:
                return f"[ERROR] {type(e).__name__}: {e}\n\n{tb}"
            return (
                "抱歉，系统出现暂时性故障"
                f"（错误代码：{hash(str(e)) & 0xFFFF:04X}）。"
                "请稍后重试。如持续出现，请联系管理员。"
            )