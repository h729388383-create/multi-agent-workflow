from dataclasses import dataclass
from typing import List

from agents import AgentResult


@dataclass
class WorkflowMetrics:
    total_agents: int
    total_elapsed_seconds: float
    total_input_chars: int
    total_output_chars: int
    estimated_tokens: int
    estimated_cost_usd: float
    pass_rate: float


def estimate_tokens(text_length: int) -> int:
    """
    Rough token estimation for demo purposes.
    In mixed Chinese and English scenarios, this uses 1 token ≈ 2 characters.
    """
    return max(1, text_length // 2)


def calculate_metrics(results: List[AgentResult]) -> WorkflowMetrics:
    total_elapsed = sum(r.elapsed_seconds for r in results)
    total_input_chars = sum(r.input_chars for r in results)
    total_output_chars = sum(r.output_chars for r in results)
    estimated_tokens = estimate_tokens(total_input_chars + total_output_chars)

    # Demo cost estimate only. Real cost depends on the selected model pricing.
    estimated_cost_usd = estimated_tokens / 1_000_000 * 0.6

    passed = sum(1 for r in results if len(r.content.strip()) > 50)
    pass_rate = passed / len(results) if results else 0

    return WorkflowMetrics(
        total_agents=len(results),
        total_elapsed_seconds=total_elapsed,
        total_input_chars=total_input_chars,
        total_output_chars=total_output_chars,
        estimated_tokens=estimated_tokens,
        estimated_cost_usd=estimated_cost_usd,
        pass_rate=pass_rate,
    )


def format_metrics(metrics: WorkflowMetrics) -> str:
    return f"""
# Workflow Metrics

- Total Agents: {metrics.total_agents}
- Total Runtime: {metrics.total_elapsed_seconds:.2f} seconds
- Total Input Characters: {metrics.total_input_chars}
- Total Output Characters: {metrics.total_output_chars}
- Estimated Tokens: {metrics.estimated_tokens}
- Estimated Cost: ${metrics.estimated_cost_usd:.6f}
- Agent Pass Rate: {metrics.pass_rate * 100:.2f}%
"""
