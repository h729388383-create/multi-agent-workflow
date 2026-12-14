import argparse
import os
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Dict, List
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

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


class ReviewRejected(RuntimeError):
    pass


def save_output(output_path: Path, task: str, results: List[AgentResult], status: str):
    metrics_text = format_metrics(calculate_metrics(results))
    lines = ["# Multi-Agent Workflow Report", f"Status: {status}"]
    if results and results[0].mock:
        lines.append("Mode: MOCK (simulated results)")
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

    temporary = output_path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output_path)


def print_result_panel(result: AgentResult):
    console.print(
        Panel(
            Text(result.content),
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

    for r in results:
        table.add_row(
            r.agent_name,
            f"{r.elapsed_seconds:.2f}s",
            str(r.input_chars),
            str(r.output_chars),
        )

    console.print(table)


def run_workflow(task: str, model: str = DEFAULT_MODEL, use_mock: bool = False) -> str:
    shared_context: Dict[str, str] = {}
    results: List[AgentResult] = []

    model = resolve_model(model)
    agent_types = (PlannerAgent, ResearcherAgent, CoderAgent, ReviewerAgent, ReporterAgent)
    console.print(Panel(Text(task), title="User Task", border_style="green"))
    console.print(f"Model: {model}" + (" (mock)" if use_mock else ""), markup=False)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex
    output_path = output_dir / f"workflow_report_{run_id}.md"
    stage = "initialization"
    try:
        with nullcontext() if use_mock else OpenAI() as client:
            for agent_type in agent_types:
                stage = agent_type.__name__
                agent = agent_type(model=model, use_mock=use_mock, client=client)
                result = agent.run(task=task, context=shared_context)
                results.append(result)
                if isinstance(agent, ReviewerAgent) and not agent.approved(result.content):
                    raise ReviewRejected(f"Review rejected. See {output_path}")
                shared_context[result.agent_name] = result.content
                save_output(output_path, task, results, f"IN PROGRESS after {stage}")
                print_result_panel(result)
    except ReviewRejected:
        save_output(output_path, task, results, "REJECTED")
        raise
    except (Exception, KeyboardInterrupt) as error:
        # Do not copy raw SDK exceptions (which may contain credentials) to the report.
        save_output(output_path, task, results, f"FAILED at {stage} ({type(error).__name__})")
        console.print(f"Partial report: {output_path}", markup=False)
        raise

    print_metrics_table(results)
    metrics_text = format_metrics(calculate_metrics(results))
    console.print(Panel(metrics_text, title="Quantified Results", border_style="magenta"))
    save_output(output_path, task, results, "COMPLETED")
    console.print(f"Report saved to: {output_path}", markup=False)
    return str(output_path)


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
        raise SystemExit(1)

    try:
        run_workflow(task=args.task, model=args.model, use_mock=args.mock)
    except ReviewRejected as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
