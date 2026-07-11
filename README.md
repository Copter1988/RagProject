# 📚 RagProject — 智能知识库系统

基于 **LangChain** + **Streamlit** + **ChromaDB** 构建的企业级 RAG（检索增强生成）智能知识助手系统。支持文档上传、向量化存储、语义检索和智能问答，适用于企业研发场景的知识管理与问答需求。

---

## ✨ 核心功能

### 1. 知识库管理
- 📤 **文档上传**：支持 `.txt` 文本文件上传，自动进行 MD5 去重
- ✂️ **文本分割**：基于 `RecursiveCharacterTextSplitter` 的智能文本分割
- 🧮 **向量化存储**：使用 DashScope Embedding 模型将文本转换为向量，存入 ChromaDB
- 📊 **知识库浏览**：查看已上传的文档及元数据信息

### 2. 智能问答
- 🤖 **RAG 问答链**：用户提问 → 语义检索 → 召回相关文档 → LLM 生成答案
- 📎 **来源引用**：回答中附带回参考资料的来源信息
- 💬 **多轮对话**：支持带历史记录的连续对话，上下文感知
- 🌊 **流式输出**：答案以打字机效果实时流式展示

### 3. 会话管理
- 💾 **会话持久化**：对话记录自动保存为 JSON 文件
- 📂 **历史会话**：侧边栏浏览和加载历史会话
- 🆕 **新建对话**：一键创建新的对话会话

---

## 🛠️ 技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| **前端框架** | Streamlit | 纯 Python 构建的 Web UI |
| **LLM 框架** | LangChain | RAG 链编排、消息历史管理 |
| **大语言模型** | 通义千问 Qwen-Plus | 阿里云 DashScope API |
| **Embedding 模型** | text-embedding-v4 | 阿里云 DashScope 文本向量化 |
| **向量数据库** | ChromaDB | 本地持久化向量存储 |
| **Python** | 3.13 | 包管理工具：conda |

---

## 📁 项目结构

```
RagProject/
├── code/                           # 源代码目录
│   ├── app.py                      # Streamlit 主应用入口（页面路由、会话管理）
│   ├── app_qa.py                   # 智能问答页面渲染
│   ├── app_file_uploader.py        # 知识库文件上传页面渲染
│   ├── rag.py                      # RAG 服务（检索链构建、LLM 调用）
│   ├── knowledge_base.py           # 知识库服务（文档上传、分割、向量化）
│   ├── vector_store.py             # 向量数据库服务（ChromaDB 封装）
│   ├── file_history_store.py       # 文件式聊天历史存储
│   ├── config_data.py              # 全局配置文件
│   ├── storage/                    # 运行时数据存储
│   │   ├── chroma_db/              # ChromaDB 持久化数据
│   │   └── md5_text                # 已上传文件的 MD5 去重记录
│   └── chat_history/               # 聊天历史记录
├── data/                           # 测试数据集（10 个企业文档样本）
│   ├── 01_technical_doc_product_structure.txt      # 技术文档/产品说明
│   ├── 02_operation_manual_cnc_equipment.txt       # 操作手册/设备操作
│   ├── 03_project_summary_smart_factory.txt        # 项目总结
│   ├── 04_industry_standard_quality_management.txt # 标准文件/质量管理
│   ├── 05_training_material_new_employee.txt       # 培训资料
│   ├── 06_meeting_minutes_quality_review.txt       # 会议纪要/评审记录
│   ├── 07_product_design_spec_industrial_robot.txt # 产品设计文档
│   ├── 08_test_report_environmental.txt            # 测试报告
│   ├── 09_process_workflow_heat_treatment.txt      # 工艺文件
│   ├── 10_troubleshooting_guide_common_issues.txt  # 故障处理指南
│   └── README_test_data.md                         # 测试数据说明
├── environment.yml                 # Conda 环境与依赖配置
├── requirements.txt                # pip 依赖清单（conda 环境内通过 pip 安装）
└── README.md                       # 本文件
```

---

## 🚀 快速开始

### 环境要求

- Python >= 3.13
- [conda](https://docs.conda.io/) / [Miniconda](https://docs.anaconda.com/miniconda/)（包管理与环境管理工具）

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd RagProject
```

### 2. 创建虚拟环境并安装依赖

```bash
# 创建名为 ragproject 的 Python 3.13 虚拟环境
conda create -n ragproject python=3.13 -y

# 激活环境
conda activate ragproject

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置 API Key

在 `code/` 目录下创建 `.env` 文件：

```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

> 💡 **获取 API Key**：前往 [阿里云 DashScope](https://dashscope.console.aliyun.com/) 开通服务并获取 API Key。

### 4. 启动应用

```bash
streamlit run code/app.py
```

浏览器访问 `http://localhost:8501` 即可使用。

---

## 📖 使用指南

### 知识库管理

1. 在侧边栏选择 **"知识库管理"**
2. 点击上传区域，选择 `.txt` 文件上传
3. 系统自动进行文本分割、向量化并存入 ChromaDB
4. 重复文件（MD5 相同）会自动跳过

### 智能问答

1. 在侧边栏选择 **"智能问答"**
2. 在底部输入框输入问题
3. AI 会检索知识库中的相关内容，并基于参考资料生成答案
4. 答案以流式方式实时展示，并附带来源信息

### 会话管理

- 点击 **"新建对话"** 开始全新会话
- 展开 **"历史会话"** 面板，选择并加载之前的对话记录
- 当前会话 ID 显示在侧边栏底部

---

## ⚙️ 配置说明

编辑 `code/config_data.py` 可调整以下参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `chunk_size` | 1024 | 文本分割块大小 |
| `chunk_overlap` | 100 | 分割块重叠长度 |
| `separators` | `["\n\n", "\n", ".", "!", "?", "。", "！", "？", " "]` | 分割分隔符优先级 |
| `max_spliter_char_number` | 1000 | 触发文本分割的最小字符数 |
| `retrieval_top_k` | 1 | 检索时返回的相关文档数 |
| `embedding_model_name` | `text-embedding-v4` | Embedding 模型 |
| `chat_model_name` | `qwen-plus` | 对话模型 |

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Web UI                      │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │  知识库管理    │  │   智能问答     │  │   会话管理     │  │
│  │  (文件上传)    │  │  (聊天界面)    │  │  (历史记录)    │  │
│  └──────┬───────┘  └──────┬───────┘  └───────┬───────┘  │
└─────────┼──────────────────┼───────────────────┼─────────┘
          │                  │                   │
          ▼                  ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ KnowledgeBase   │ │   RagService    │ │ FileChatMessage │
│   Service       │ │                 │ │    History      │
│                 │ │ ┌─────────────┐ │ │                 │
│ • MD5 去重      │ │ │  Retriever  │ │ │ • JSON 序列化   │
│ • 文本分割       │ │ │  (ChromaDB) │ │ │ • 文件持久化    │
│ • 向量化入库     │ │ └──────┬──────┘ │ │                 │
└────────┬────────┘ │        │        │ └─────────────────┘
         │           │        ▼        │
         ▼           │ ┌─────────────┐ │
┌─────────────────┐  │ │   LLM 生成   │ │
│    ChromaDB     │◄─┘ │ (Qwen-Plus) │ │
│  (向量数据库)    │    │             │ │
└─────────────────┘    └─────────────┘ │
```

**数据流**：
1. 文档上传 → MD5 去重 → `RecursiveCharacterTextSplitter` 分割 → `DashScopeEmbeddings` 向量化 → 存入 ChromaDB
2. 用户提问 → ChromaDB 语义检索 → 召回 Top-K 相关文档片段 → 拼入 Prompt → Qwen-Plus 生成答案 → 流式返回
3. 对话记录 → `FileChatMessageHistory` 序列化为 JSON → 保存至 `chat_history/` 目录

---

## 📝 测试数据

`data/` 目录包含 10 个模拟企业研发场景的测试文档，涵盖：

- 技术文档、产品设计文档
- 操作手册、设备操作说明
- 项目总结、会议纪要
- 质量标准、测试报告
- 培训资料、工艺文件、故障处理指南

详细说明见 `data/README_test_data.md`。

---

## 🔧 常见问题

### SSL 证书错误（Windows）

项目已内置 `certifi` 证书补丁（`app.py` 顶部），自动绕过 Windows 系统证书存储问题。

### ChromaDB 数据迁移

向量数据存储在 `code/storage/chroma_db/`，聊天记录存储在 `code/chat_history/`。迁移时复制这两个目录即可。
