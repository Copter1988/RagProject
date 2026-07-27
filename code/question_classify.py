# 问题分类模块
#
# 使用 LLM 对用户问题进行语义分类，输出问题类型、检索关键词和置信度。
# 分类结果用于后续选取差异化的 Prompt 模板和检索策略。

from enum import Enum
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


class QuestionType(str, Enum):
    """问题类型枚举 —— 值与 prompt.py 的 TYPE_TO_PROMPT 键一一对应"""
    TECH_RD = "技术研发类"           # 产品规格、技术指标、性能参数、设计原理
    MANUFACTURING = "生产工艺类"      # 工艺流程、工艺参数、工装夹具、制造方法
    EQUIPMENT = "设备运维类"          # 设备操作、故障代码、维修保养、校准方法
    QUALITY = "质量标准类"            # 国标/行标/企标、检验规范、质量判定
    PROJECT = "项目管理类"            # 项目立项、进度计划、资源分配、风险控制
    POLICY = "制度流程类"             # 审批流程、管理制度、安全规范
    TRAINING = "人员培训类"           # 岗位职责、操作培训、安全培训
    DIAGNOSIS = "问题诊断类"          # 故障原因分析、质量问题归因、异常排查


class QuestionClassify(BaseModel):
    """LLM 结构化输出模型"""
    question_type: QuestionType = Field(description="问题类型")
    keywords: str = Field(description="提取的关键搜索词（用空格分隔）")
    confidence: float = Field(description="分类置信度 0-1", ge=0.0, le=1.0)


class QuestionClassifier:
    """使用大模型对用户问题进行语义分类"""

    def __init__(self, llm):
        """
        参数:
            llm: LangChain ChatModel 实例（如 ChatOpenAI）
        """
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=QuestionClassify)

    def classify(self, question: str) -> QuestionClassify | None:
        """
        对问题进行分类，失败时返回 None（上游降级为通用模板）

        参数:
            question: 用户输入的原始问题
        返回:
            QuestionClassify 或 None
        """
        prompt = f"""分析以下用户问题，判断问题类型并提取检索关键词。

问题类型定义：
- 技术研发类：询问产品规格、技术指标、性能参数、设计原理、材料选型
- 生产工艺类：询问工艺流程、工艺参数、工装夹具、制造方法
- 设备运维类：询问设备操作、维护方法、故障代码、维修保养、校准方法
- 质量标准类：询问质量标准、行业规范、检验规范、质量判定
- 项目管理类：询问项目立项、进度计划、资源分配、风险控制
- 制度流程类：询问审批流程、管理制度、安全规范、合规要求
- 人员培训类：询问岗位职责、操作培训、安全培训、技能要求
- 问题诊断类：询问故障原因、质量问题归因、异常排查、解决方案

{self.parser.get_format_instructions()}

用户问题：{question}
"""
        try:
            response = self.llm.invoke(prompt)
            result = self.parser.parse(response.content)
            return result
        except Exception:
            return None
