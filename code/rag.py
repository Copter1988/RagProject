# ============================================================================
# rag.py — RAG（检索增强生成）服务
# 构建 LangChain 链：用户提问 → 向量检索 → 拼接 Prompt → LLM 生成答案
# ============================================================================

from typing import List
from operator import itemgetter

import os
import dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnableWithMessageHistory,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings

from vector_store import VectorStoreService
from file_history_store import get_history
import config_data as config

# 加载环境变量，并将 DashScope 的配置映射到 OpenAI 兼容接口
dotenv.load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")
os.environ["OPENAI_BASE_URL"] = os.getenv("DASHSCOPE_BASE_URL")
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL")

if not api_key:
    raise ValueError(
        "未检测到 DASHSCOPE_API_KEY，请在 code/.env 文件中配置或设置系统环境变量"
    )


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
            ("system", "以我的参考资料为主，简介专业的回答用户问题,同时给出信息来源。参考资料：{context}"),
            MessagesPlaceholder("history"),
            ("human", "请回答用户问题：{input}")
        ])

        # 3. 初始化大语言模型（通过 OpenAI 兼容接口调用 DashScope Qwen-Plus）
        self.chat_model = ChatOpenAI(model=config.chat_model_name)

        # 4. 构建 RAG 处理链
        self.chain = self.build_chain()

    def build_chain(self):
        """
        构建 RAG 处理链

        链结构 (LCEL 管道):
        ┌─────────────────┐
        │  用户输入 {input} │
        └────────┬────────┘
                 │
        ┌────────▼────────┐
        │ RunnableParallel │  ← 并行执行三条分支
        │ ├ context: 检索  │     ① 输入 → retriever → format_docs → 检索结果文本
        │ ├ input:   直传  │     ② 用户输入原样传递
        │ └ history: 直传  │     ③ 历史消息原样传递
        └────────┬────────┘
                 │
        ┌────────▼────────┐
        │  PromptTemplate  │  ← 将三者填入 Prompt 模板
        └────────┬────────┘
                 │
        ┌────────▼────────┐
        │   ChatOpenAI     │  ← LLM 根据 Prompt 生成回答
        └────────┬────────┘
                 │
        ┌────────▼────────┐
        │ StrOutputParser  │  ← 解析 LLM 输出为纯文本字符串
        └────────┬────────┘
                 │
        ┌────────▼────────┐
        │ RunnableWith     │  ← 自动管理对话历史（读取/保存）
        │ MessageHistory   │
        └─────────────────┘

        返回:
            带消息历史管理的可运行链对象
        """
        # 获取 ChromaDB 检索器
        retriever = self.vector_service.get_retriever()

        def format_docs(docs: List[Document]) -> str:
            """
            将检索到的文档列表格式化为 Prompt 可用的文本

            参数:
                docs: 向量检索返回的文档对象列表

            返回:
                格式化后的文档文本，包含正文和元数据信息。
                未检索到文档时返回 "无相关资料"。
            """
            if not docs:
                return "无相关资料"

            result = ""
            for doc in docs:
                result += f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n"
            return result

        # 构建 LCEL 链
        # RunnableParallel: 并行处理多条数据流
        #   context: itemgetter("input") 提取用户输入 → retriever 检索 → format_docs 格式化
        #   input:   用户输入原样透传
        #   history: 历史消息原样透传
        chain = (
            RunnableParallel(
                context=itemgetter("input") | retriever | format_docs,
                input=itemgetter("input"),
                history=itemgetter("history"),
            )
            | self.prompt_template      # 填入 Prompt 模板
            | self.chat_model            # LLM 生成
            | StrOutputParser()          # 解析输出
        )

        # 包装为带消息历史的链
        # get_history: 工厂函数，根据 session_id 加载/创建聊天历史
        # input_messages_key: 输入数据中用户消息的键名
        # history_messages_key: 输入数据中历史消息的键名
        return RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )