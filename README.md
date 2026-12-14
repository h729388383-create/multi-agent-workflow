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
- API 返回的输入、输出 token 用量和标准文本费用估算
- 审查意见、评分和运行状态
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

五个角色共用 `agents.py` 中的 `DEFAULT_MODEL`，默认使用 `gpt-6.3-astra`。旧脚本传入 `--model gpt-6.2-astra` 或 `--model 6.2A` 时会自动升级。支持结构化输出的其他模型仍可通过 `--model` 显式指定。一次运行共用一个 API 客户端，各角色独立发送请求。报告记录 API 返回的模型名。

## 运行真实模型

```bash
python main.py --task "设计一个 AI 驱动的个人知识库助手，能够自动整理文档、生成摘要、回答问题并输出学习计划。"
```

## 运行 Mock Demo

不需要 API Key：

```bash
python main.py --mock
```

## 审查与运行记录

规划、调研和代码草案完成后，审查员返回 `approved`、`score` 和 `feedback`。只有明确通过、评分大于零且反馈非空时，流程才会调用报告生成角色。评分是审查员的判断，不能代替自动化测试。模拟模式的评分固定，仅用于演示。

每次运行有独立的 `outputs/workflow_report_<时间>_<随机编号>.md` 文件。每完成一步就原子替换该文件。请根据文件顶部的状态判断结果能否交付。

| 状态 | 含义 |
| --- | --- |
| IN PROGRESS | 已保存部分结果，尚未完成 |
| REJECTED | 审查未通过，保留意见，跳过报告生成 |
| FAILED | 出现异常，例如审查格式错误或 API 输出截断，保留已有结果 |
| COMPLETED | 五个步骤完成，模拟运行另有 MOCK 标记 |

拒审和异常均返回非零退出码。记录中可能含任务原文和中间结果，请按项目要求保管。当前没有自动重跑或断点续跑。

费用按各次已记录响应的 token 用量和 [GPT-6.3 Astra 标准文本单价](https://developers.openai.com/api/docs/models/gpt-6.3-astra) 估算，区分缓存读取和长上下文。未计入额外缓存写入、其他服务等级及未记录的请求。缺少用量或没有对应费率时显示 N/A，模拟调用计零。实际收费以账单为准。

## 离线验证

```bash
python -m unittest -v
```

测试使用本地模拟 HTTP 响应检查 SDK 发出的请求，不需要 API 密钥。

## 后续架构升级

1. 审查未通过时，根据反馈交给原角色修改一次并重新审查。设置最大调用次数和费用上限，保留两版结果，对比首次通过率与返工通过率。
2. 按子任务依赖传递结构化字段，减少每次重复发送全部上游文本。先在同一批任务中比较 token 用量、总耗时和验收结果，再并行执行独立调研项。
3. 为代码草案增加可复现的测试记录，为调研结论增加可核查的来源。目前调研角色仅使用模型和上游上下文，代码角色只输出草案。

## 技术栈

- Python
- OpenAI API
- 多 Agent 协作架构
- Markdown 报告生成
- 自动化指标统计

## 项目用途

这个项目适合作为 AI Agent 能力展示项目，可用于提交 GitHub 链接、运行截图、Agent 工作流日志和生成报告截图。
