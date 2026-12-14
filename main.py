import argparse
import os
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agents import (
    DEFAULT_MODEL,
    resolve_model,
    AgentResult,
    PlannerAgent,
    ResearcherAgent,
    CoderAgent,
    ReviewerAgent,
    ReporterAgent,
)
from metrics import calculate_metrics, format_metrics


console = Console()


def save_output(task: str, results: List[AgentResult], metrics_text: str) -> str:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"workflow_report_{timestamp}.md"

    lines = []
    lines.append("# Multi-Agent Workflow Report\n")
    lines.append(f"Generated At: {datetime.now().isoformat()}\n")
    lines.append("\n## User Task\n")
    lines.append(task)

    for result in results:
        lines.append(f"\n\n## {result.agent_name}\n")
        lines.append(f"- Model: {result.model}")
        lines.append(f"- Runtime: {result.elapsed_seconds:.2f}s")
        lines.append(f"- Input Characters: {result.input_chars}")
        lines.append(f"- Output Characters: {result.output_chars}")
        lines.append("\n")
        lines.append(result.content)

    lines.append("\n\n")
    lines.append(metrics_text)

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return str(output_path)


def print_result_panel(result: AgentResult):
    console.print(
        Panel(
            result.content,
            title=f"{result.agent_name} | {result.elapsed_seconds:.2f}s",
            border_style="cyan",
        )
    )


def print_metrics_table(results: List[AgentResult]):
    table = Table(title="Agent Execution Summary")
    table.add_column("Agent")
    table.add_column("Runtime")
    table.add_column("Input Chars")
    table.add_column("Output Chars")
    table.add_column("Status")

    for r in results:
        status = "PASS" if len(r.content.strip()) > 50 else "LOW_OUTPUT"
        table.add_row(
            r.agent_name,
            f"{r.elapsed_seconds:.2f}s",
            str(r.input_chars),
            str(r.output_chars),
            status,
        )

    console.print(table)


def run_workflow(task: str, model: str = DEFAULT_MODEL, use_mock: bool = False) -> str:
    shared_context: Dict[str, str] = {}
    results: List[AgentResult] = []

    model = resolve_model(model)
    agent_types = (PlannerAgent, ResearcherAgent, CoderAgent, ReviewerAgent, ReporterAgent)
    console.print(Panel(task, title="User Task", border_style="green"))
    console.print(f"Model: {model}" + (" (mock)" if use_mock else ""), markup=False)

    with nullcontext() if use_mock else OpenAI() as client:
        for agent_type in agent_types:
            agent = agent_type(model=model, use_mock=use_mock, client=client)
            result = agent.run(task=task, context=shared_context)
            results.append(result)
            shared_context[result.agent_name] = result.content
            print_result_panel(result)

    metrics = calculate_metrics(results)
    metrics_text = format_metrics(metrics)

    print_metrics_table(results)
    console.print(Panel(metrics_text, title="Quantified Results", border_style="magenta"))

    output_path = save_output(task, results, metrics_text)
    console.print(f"\n[bold green]Report saved to:[/bold green] {output_path}")
    return output_path


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="A measurable multi-agent collaboration workflow."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="设计一个 AI 驱动的个人知识库助手，能够自动整理文档、生成摘要、回答问题并输出学习计划。",
        help="The user task for the multi-agent workflow.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="OpenAI model for all roles (default: %(default)s).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run without calling OpenAI API. Useful for demo or testing.",
    )

    args = parser.parse_args()

    if not args.mock and not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[bold red]OPENAI_API_KEY not found.[/bold red]\n"
            "Please create a .env file with:\n"
            "OPENAI_API_KEY=your_api_key\n\n"
            "Or run with --mock for demo mode."
        )
        return

    run_workflow(task=args.task, model=args.model, use_mock=args.mock)


if __name__ == "__main__":
    main()
