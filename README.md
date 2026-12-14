# Multi-Agent Workflow Demo

这是一个多 Agent 协作系统 Demo，用于展示如何使用多个 AI Agent 协同完成复杂任务，并输出可量化结果。

## 项目亮点

本项目包含 5 个 Agent：

1. Planner Agent：负责拆解任务
2. Researcher Agent：负责背景调研
3. Coder Agent：负责技术方案和代码草案
4. Reviewer Agent：负责质量审查
5. Reporter Agent：负责生成最终报告

系统会自动记录：

- 每个 Agent 的运行时间
- 输入字符数
- 输出字符数
- 估算 token 使用量
- 估算成本
- Agent 输出通过率
- 最终 Markdown 报告

## 安装

```bash
pip install -r requirements.txt
```

## 配置 API Key

创建 `.env` 文件：

```bash
OPENAI_API_KEY=your_api_key_here
```

注意：不要把 `.env` 上传到 GitHub。仓库里只需要保留 `.env.example`。

## 模型配置

五个角色共用 `agents.py` 中的 `DEFAULT_MODEL`，默认使用 `gpt-6.3-astra`。旧脚本传入 `--model gpt-6.2-astra` 或 `--model 6.2A` 时会自动升级。其他模型仍可通过 `--model` 显式指定。一次运行共用一个 API 客户端，各角色独立发送请求。报告记录 API 返回的模型名。

## 运行真实模型

```bash
python main.py --task "设计一个 AI 驱动的个人知识库助手，能够自动整理文档、生成摘要、回答问题并输出学习计划。"
```

## 运行 Mock Demo

不需要 API Key：

```bash
python main.py --mock
```

## 示例输出

运行后会在 `outputs/` 目录生成报告：

```bash
outputs/workflow_report_20250101_120000.md
```

报告包含每个 Agent 的输出和完整量化指标。

## 可量化结果示例

在测试任务中，该多 Agent 系统可以在 1-3 分钟内完成一个初步项目方案设计，输出内容包括需求拆解、调研摘要、技术架构、风险评审和最终报告。

相比人工完成同类方案文档所需的 1-2 小时，本系统可将初稿生成时间缩短约 80% 以上。

## 技术栈

- Python
- OpenAI API
- 多 Agent 协作架构
- Markdown 报告生成
- 自动化指标统计

## 项目用途

这个项目适合作为 AI Agent 能力展示项目，可用于提交 GitHub 链接、运行截图、Agent 工作流日志和生成报告截图。
