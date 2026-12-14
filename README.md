# EverMind

面向知识工作者的持续学习型个人智能体（Persistent · Proactive · Self-evolving）。

> Remember. Act. Learn. Evolve.

需求与背景见 [开发报告.md](开发报告.md)，当前范围与验收标准见 [docs/spec.md](docs/spec.md)，任务进度见 [docs/task.md](docs/task.md)。

## 当前状态

阶段 0（工程初始化）：仅提供最小可运行 CLI 入口，尚未实现模型、工具、Agent Loop 或业务功能。

## 环境要求

- Python 3.12+（由 uv 管理）
- [uv](https://docs.astral.sh/uv/)

## 快速开始

```bash
uv sync
uv run python -m evermind --help
uv run python -m evermind --version
```

## 开发

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## 目录结构

```text
configs/            非敏感配置示例
docs/               需求与任务文档
src/evermind/       正式源码（src-layout）
tests/unit/         单元测试
```
