# 📚 RagProject — 智能知识库系统

基于 **LangChain** + **Streamlit** + **ChromaDB** + **DashScope** 构建的企业级 RAG（检索增强生成）智能知识助手，覆盖制造业/工业领域的知识管理与智能问答需求。

---

## ✨ 核心功能

### 1. 知识库管理
- 📤 **多格式上传**：支持 `.txt` / `.pdf` / `.docx` 文件上传，自动编码检测与 MD5 去重
- ✂️ **智能文本分割**：基于 `RecursiveCharacterTextSplitter` 的中文友好分割（chunk_size=1024, overlap=100）
- 🏷️ **增强元数据**：每个分块自动标注文档类型、片段位置、字符数、入库时间、操作者
- 🧮 **向量化存储**：DashScope `text-embedding-v4` → ChromaDB 持久化（余弦相似度）

### 2. 智能问答
- 🔀 **问题分类路由**：LLM 自动将问题归入 8 大类（技术研发/生产工艺/设备运维/质量标准/项目管理/制度流程/人员培训/问题诊断），匹配差异化 CoT Prompt 模板
- 🔍 **混合检索**：向量语义检索 + BM25 关键词检索（RRF 融合），兼顾语义与精确匹配；可选纯向量模式
- 🎯 **云端重排序**：DashScope `gte-rerank-v2` API 精排候选文档，无需下载本地模型
- 🛡️ **防幻觉**：三层约束（仅据资料回答 + 标注来源 + 无资料时明确告知）
- 🔄 **三级检索降级**：原始查询 → 查询变体扩展（LLM 生成 3 个同义查询）→ 友好提示
- 📝 **查询改写**：多轮对话自动补全省略与指代消解（带 LRU 缓存，首轮跳过）
- 📜 **历史压缩**：长对话超 token 阈值自动摘要压缩，保留最近 4 轮原始消息

### 3. 会话管理
- 💾 **SQLite 持久化**：增量写入，支持多会话并发与历史加载
- 📂 **历史会话浏览**：侧边栏预览、加载和切换历史会话

### 4. 评估测试
- 📊 **自动化评估框架**：10 题制造业测试集，量化关键词召回率与响应延迟
- ⚡ **异步并行执行**：`asyncio.gather` 并发跑全部题目，10 题从 ~6.5min 缩短至 ~55s
- 🔬 **独立 session 隔离**：每题独立会话，避免历史污染
- 🧩 **链内并行**：检索与分类在 `RunnableParallel` 中并行执行

---

## 🛠️ 技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| **前端框架** | Streamlit | 纯 Python Web UI |
| **LLM 编排** | LangChain LCEL | 链式处理管道 + RunnableParallel |
| **大语言模型** | 通义千问 qwen3.7-flash | 阿里云 DashScope（OpenAI 兼容接口） |
| **Embedding** | text-embedding-v4 | 阿里云 DashScope |
| **向量数据库** | ChromaDB | 本地持久化，余弦相似度 |
| **重排序** | gte-rerank-v2 | DashScope 云端 API（零本地模型下载） |
| **文档解析** | PyPDF2 + python-docx | PDF / Word / TXT 统一解析 |
| **分词 / Token** | jieba + tiktoken | 中文分词 / Token 计数（cl100k_base） |
| **Python** | ≥ 3.10 | |

---

## 📁 项目结构

```
RagProject/
├── code/                                # 源代码（~1600 行）
│   ├── app.py                           # Streamlit 主入口（页面路由 / 会话管理）
│   ├── app_qa.py                        # 智能问答界面（含检索来源调试面板）
│   ├── app_file_uploader.py             # 文件上传界面（TXT/PDF/DOCX）
│   ├── rag.py                           # RAG 核心处理链（472 行）
│   │   ├── build_chain()                #   构建 LCEL 链（压缩→改写→并行检索+分类→生成）
│   │   ├── rewrite_query()              #   查询改写（含 LRU 缓存，首轮跳过）
│   │   ├── retrieve_with_fallback()     #   三级降级检索
│   │   ├── retrieve_and_filter()        #   混合/纯向量检索 + 分数过滤
│   │   ├── rerank()                     #   DashScope gte-rerank-v2 重排序
│   │   ├── classify_and_select_prompt() #   问题分类 → 8 类差异化 Prompt
│   │   └── safe_invoke()                #   带异常处理的调用入口
│   ├── vector_store.py                  # 向量检索 + BM25 混合检索（RRF 融合）
│   ├── knowledge_base.py                # 文档上传 / MD5 去重 / 分割 / 向量化入库
│   ├── question_classify.py             # LLM 问题分类器（8 大类 + Pydantic 结构化输出）
│   ├── prompt.py                        # 8 类差异化 CoT Prompt 模板 + 防幻觉规则
│   ├── examples.py                      # 5 个制造业领域 Few-Shot 示例
│   ├── history_compression.py           # 对话历史 Token 计数与摘要压缩
│   ├── chat_history_store.py            # SQLite 聊天历史（增量写入 / 多会话）
│   ├── file_history_store.py            # JSON 文件历史（备选方案）
│   ├── document_parser.py               # PDF / Word / TXT 统一解析器（编码自动检测）
│   ├── config_data.py                   # 全局配置集中管理
│   └── eval/                            # 评估测试模块
│       ├── evaluate.py                  # 自动化评估脚本（异步并行，asyncio.gather）
│       └── test_question.json           # 10 题制造业测试集（easy×2, medium×5, hard×3）
├── data/                                # 10 个制造业测试文档（~37KB）
│   ├── 01_技术文档_智能传感器SW-800规格书.txt
│   ├── 02_操作手册_CNC加工中心VMC-850日常维护指南.txt
│   ├── 03_项目总结_智能工厂MES系统实施项目.txt
│   ├── 04_标准规范_质量管理体系ISO9001不合格品控制程序.txt
│   ├── 05_培训资料_新员工入职安全生产培训手册.txt
│   ├── 06_会议纪要_2024年Q3质量评审会议纪要.txt
│   ├── 07_设计文档_IR-600工业机器人产品设计规格书.txt
│   ├── 08_测试报告_G-200齿轮耐久性测试验证报告.txt
│   ├── 09_工艺文件_齿轮渗碳热处理工艺规程.txt
│   ├── 10_故障处理_数控机床常见故障诊断与维修手册.txt
│   └── README_test_data.md              # 测试数据详细说明
├── requirements.txt                     # 依赖清单
├── .gitignore
└── README.md
```

---

## 🚀 快速开始

### 1. 环境要求

- Python ≥ 3.10
- [conda](https://docs.conda.io/) 或 [venv](https://docs.python.org/3/library/venv.html)（推荐使用虚拟环境）

### 2. 克隆项目

```bash
git clone <your-repo-url>
cd RagProject
```

### 3. 安装依赖

```bash
# 创建并激活虚拟环境（可选）
conda create -n rag python=3.10
conda activate rag

# 安装全部依赖
pip install -r requirements.txt
```

> 混合检索需要 `rank_bm25` 和 `jieba`（默认关闭），如不需要可跳过安装，系统自动使用纯向量检索。

### 4. 配置 API Key

在项目根目录或 `code/` 下创建 `.env` 文件：

```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

> 💡 前往 [阿里云 DashScope](https://dashscope.console.aliyun.com/) 开通服务获取 API Key。

### 5. 启动应用

```bash
cd code
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

---

## 📖 使用指南

### 知识库管理

1. 侧边栏选择 **"知识库管理"**
2. 上传 `.txt` / `.pdf` / `.docx` 文件
3. 系统自动分割、向量化并存入 ChromaDB
4. 重复文件（MD5 相同）自动跳过

### 智能问答

1. 侧边栏选择 **"智能问答"**
2. 输入问题（如"SW-800 智能传感器的防护等级和通信协议有哪些？"）
3. AI 自动分类 → 检索知识库 → 生成带来源引用的答案
4. 展开 **"🔍 查看检索来源"** 面板查看检索细节

### 会话管理

- **新建对话**：清空当前会话，生成新会话 ID
- **历史会话**：展开浏览和加载之前的对话
- 当前会话 ID 显示在侧边栏底部

---

## 🏗️ 系统架构

```
用户输入
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  ① 历史压缩   ── Token 计数 → 超阈值（8000）时摘要压缩   │
│  ② 查询改写   ── 指代消解 / 省略补全（首轮跳过 + LRU 缓存）│
│                                                         │
│  ┌─ ③ 检索+重排 ─┐    ┌─ ④ 问题分类 ─┐                  │
│  │  向量检索      │    │  LLM 8 大类   │   ← 并行执行    │
│  │  混合检索(RRF) │    │  选 Prompt 模板│                 │
│  │  三级降级      │    └──────────────┘                  │
│  │  gte-rerank-v2 │                                      │
│  └───────────────┘                                       │
│                                                         │
│  ⑤ 答案生成   ── 差异化 CoT Prompt + 防幻觉规则           │
│                  + Few-Shot 示例 + 历史消息               │
└─────────────────────────────────────────────────────────┘
    │
    ▼
带来源引用的结构化答案（核心结论 / 详细说明 / 信息来源 / 完整元数据）
```

---

## ⚙️ 配置说明

编辑 `code/config_data.py`：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `chunk_size` | 1024 | 文本分割块大小 |
| `chunk_overlap` | 100 | 分割块重叠长度 |
| `retrieval_top_k` | 4 | 初检返回文档数 |
| `retrieval_final_k` | 3 | 重排序后最终返回数 |
| `retrieval_score_threshold` | 0.3 | 余弦距离最低阈值 |
| `use_hybrid_search` | False | 是否启用混合检索（需 rank_bm25 + jieba） |
| `hybrid_alpha` | 0.5 | 向量检索权重（0~1），越大越偏向语义 |
| `max_context_tokens` | 28000 | 上下文窗口上限 |
| `max_history_tokens` | 8000 | 历史消息 token 上限 |
| `max_retrieval_tokens` | 12000 | 检索文档 token 上限 |
| `embedding_model_name` | text-embedding-v4 | DashScope Embedding 模型 |
| `chat_model_name` | qwen3.7-flash | DashScope 对话模型 |

---

## 📊 评估测试

```bash
cd code/eval
python evaluate.py [output_file.json]
```

10 道题并行执行，输出示例：

```json
{
  "total": 10,
  "passed": 9,
  "pass_rate": "90.0%",
  "total_time": "55.4s",
  "avg_latency": "40.15s",
  "avg_keyword_recall": "0.894"
}
```

| 指标 | 说明 |
|------|------|
| `passed` | keyword_recall ≥ 60% 的题目数 |
| `total_time` | 并行执行的总耗时（≈ 最慢那道题的时间） |
| `avg_latency` | 各题平均耗时（仅供参考，实际并行不叠加） |
| `avg_keyword_recall` | 期望关键词的平均命中率 |

---

## 🔧 常见问题

### Windows GBK 编码问题

`evaluate.py` 终端打印包含 emoji 字符时可能报 `UnicodeEncodeError`。不影响 JSON 结果文件的正常写入。如需修复终端显示，在脚本开头添加：

```python
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
```

### SSL 证书错误（Windows）

项目已内置 `certifi` 证书补丁，自动绕过 Windows 系统证书问题。

### ChromaDB 首次启动需重建

如果修改了 `collection_metadata`（如距离度量），需删除旧数据重建：

```bash
rm -rf code/storage/chroma_db/
```

重新上传文档即可。

### 混合检索缺少依赖

`config_data.py` 中 `use_hybrid_search = False`（默认关闭）。如需启用：

```bash
pip install rank_bm25 jieba
```

然后将配置改为 `True`。

---

## 📄 许可

本项目仅用于学术研究与学习目的。
