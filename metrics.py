from dataclasses import dataclass
from typing import List, Optional

from agents import AgentResult


@dataclass
class WorkflowMetrics:
    total_agents: int
    total_elapsed_seconds: float
    total_input_chars: int
    total_output_chars: int
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    estimated_cost_usd: Optional[float]


def estimate_cost(result: AgentResult) -> Optional[float]:
    """Standard text pricing only. See https://developers.openai.com/api/docs/models/gpt-6.3-astra"""
    if result.mock:
        return 0.0
    if not (result.model == "gpt-6.3-astra" or result.model.startswith("gpt-6.3-astra-")):
        return None
    if result.input_tokens is None or result.output_tokens is None:
        return None
    rates = (16, 0.80, 60) if result.input_tokens > 272_000 else (8, 0.40, 40)
    uncached = result.input_tokens - result.cached_tokens
    return (uncached * rates[0] + result.cached_tokens * rates[1] + result.output_tokens * rates[2]) / 1e6


def calculate_metrics(results: List[AgentResult]) -> WorkflowMetrics:
    costs = [estimate_cost(r) for r in results]
    return WorkflowMetrics(
        total_agents=len(results),
        total_elapsed_seconds=sum(r.elapsed_seconds for r in results),
        total_input_chars=sum(r.input_chars for r in results),
        total_output_chars=sum(r.output_chars for r in results),
        input_tokens=sum(r.input_tokens for r in results) if all(r.input_tokens is not None for r in results) else None,
        output_tokens=sum(r.output_tokens for r in results) if all(r.output_tokens is not None for r in results) else None,
        estimated_cost_usd=sum(costs) if None not in costs else None,
    )


def format_metrics(metrics: WorkflowMetrics) -> str:
    cost = metrics.estimated_cost_usd
    price = "N/A" if cost is None else f"${cost:.6f}"
    return f"""
# Workflow Metrics

- Recorded responses: {metrics.total_agents}
- Agent time: {metrics.total_elapsed_seconds:.2f} seconds
- Total Input Characters: {metrics.total_input_chars}
- Total Output Characters: {metrics.total_output_chars}
- Input Tokens: {metrics.input_tokens if metrics.input_tokens is not None else 'N/A'}
- Output Tokens: {metrics.output_tokens if metrics.output_tokens is not None else 'N/A'}
- Estimated Cost (recorded responses, standard text rates): {price}
"""
