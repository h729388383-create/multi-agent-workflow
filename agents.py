import os
import time
from dataclasses import dataclass
from typing import Dict, Optional

from openai import OpenAI


DEFAULT_MODEL = "gpt-6.3-astra"


def resolve_model(model: Optional[str] = None) -> str:
    """Keep existing launch scripts on the current Astra model."""
    name = (model or DEFAULT_MODEL).strip()
    if not name:
        raise ValueError("Model name cannot be blank")
    if name.lower() in {"6.2a", "6.3a", "gpt-6.2-astra", DEFAULT_MODEL}:
        return DEFAULT_MODEL
    return name


@dataclass
class AgentResult:
    agent_name: str
    content: str
    elapsed_seconds: float
    input_chars: int
    output_chars: int
    model: str = DEFAULT_MODEL


class BaseAgent:
    def __init__(
        self,
        name: str,
        role: str,
        model: str = DEFAULT_MODEL,
        temperature: Optional[float] = None,
        use_mock: bool = False,
        client: Optional[OpenAI] = None,
    ):
        self.name = name
        self.role = role
        self.model = resolve_model(model)
        self.temperature = temperature
        self.use_mock = use_mock

        if not use_mock:
            self.client = client or OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            self.client = None

    def run(self, task: str, context: Optional[Dict[str, str]] = None) -> AgentResult:
        context = context or {}
        start = time.time()
        prompt = self._build_prompt(task, context)

        actual_model = self.model
        if self.use_mock:
            content = self._mock_response(task, context)
        else:
            options = {}
            if self.temperature is not None and self.model != DEFAULT_MODEL:
                options["temperature"] = self.temperature
            response = self.client.chat.completions.create(
                model=self.model,
                **options,
                messages=[
                    {"role": "system", "content": self.role},
                    {"role": "user", "content": prompt},
                ],
            )
            actual_model = response.model or self.model
            content = response.choices[0].message.content or ""

        elapsed = time.time() - start

        return AgentResult(
            agent_name=self.name,
            content=content,
            elapsed_seconds=elapsed,
            input_chars=len(prompt),
            output_chars=len(content),
            model=actual_model,
        )

    def _build_prompt(self, task: str, context: Dict[str, str]) -> str:
        context_text = "\n\n".join([f"## {key}\n{value}" for key, value in context.items()])
        return f"""
你是 {self.name}。

你的任务：
{task}

已有上下文：
{context_text if context_text else "暂无"}

请给出结构化、可执行、具体的输出。
"""

    def _mock_response(self, task: str, context: Dict[str, str]) -> str:
        return f"""
这是 {self.name} 的模拟输出。

任务：{task}

基于当前上下文，本 Agent 给出了结构化分析结果。
如果接入真实 OpenAI API，会在这里返回模型生成内容。

当前已接收上下文数量：{len(context)}
"""


class PlannerAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(
            name="Planner Agent",
            role="""
你是项目规划 Agent。
你负责把用户的大目标拆解为清晰的执行计划。
输出必须包含：
1. 核心目标
2. 子任务拆解
3. 每个子任务的输入和输出
4. 推荐的执行顺序
5. 风险点
""",
            **kwargs,
        )


class ResearcherAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(
            name="Researcher Agent",
            role="""
你是调研 Agent。
你负责根据任务目标生成背景研究、竞品分析、用户需求、可行性判断。
输出必须包含：
1. 背景信息
2. 目标用户
3. 竞品或类似方案
4. 机会点
5. 风险和限制
""",
            **kwargs,
        )


class CoderAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(
            name="Coder Agent",
            role="""
你是代码实现 Agent。
你负责把规划和调研结果转化为技术方案或代码草案。
输出必须包含：
1. 技术架构
2. 核心模块
3. 关键伪代码或示例代码
4. 依赖项
5. 后续可扩展方向
""",
            **kwargs,
        )


class ReviewerAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(
            name="Reviewer Agent",
            role="""
你是审查 Agent。
你负责检查前面 Agent 的输出质量。
你需要指出：
1. 是否满足用户目标
2. 逻辑是否完整
3. 技术方案是否可行
4. 缺失信息
5. 改进建议
最后给出 0 到 100 的评分。
""",
            **kwargs,
        )


class ReporterAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(
            name="Reporter Agent",
            role="""
你是报告生成 Agent。
你负责把所有 Agent 的结果整合成最终交付物。
输出必须包含：
1. 项目摘要
2. Agent 协作流程
3. 最终方案
4. 可量化结果
5. 结论
""",
            **kwargs,
        )
