# EverMind

**把本地笔记、AI 对话和项目记录变成可以追溯原文的个人知识库。**

准备面试时，你可能记得某个性能指标，却想不起它是当初的目标，还是后来测出的结果。EverMind 会把问题拆开，按项目和指标查找原文，标明哪些有依据、哪些有冲突、哪些还缺资料。

## 快速体验

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.12 或更高版本。首次同步会安装依赖。内置演示无需 API 密钥，也无需下载模型权重。

```bash
git clone https://github.com/Astar711/EverMind.git
cd EverMind
uv sync --locked
uv run evermind demo --web
```

打开 [本地工作台](http://127.0.0.1:8765/)，在「知识问答」中试试这两个问题。

| 试着问 | 可以观察到什么 |
| --- | --- |
| 检索 P95 延迟实测是多少？ | 有多个项目符合时，先选择项目，再继续原问题。 |
| 青松项目的检索 P95 和 P99 实测延迟是多少？ | 回查 P95 实测原文，区分目标值，并指出 P99 缺少依据。 |

演示使用临时数据库和程序生成的虚构资料，正常退出后清理。按 `Ctrl+C` 停止服务。只想在终端看演示可运行 `uv run evermind demo`。

## 日常使用

将示例文件名换成你愿意导入的笔记路径。下列命令使用持久化的个人库。

```bash
uv run evermind library add "notes/RAG.md"
uv run evermind ask "我的笔记里如何解释 RAG？"
uv run evermind review
uv run evermind serve
```

| 场景 | 能做什么 |
| --- | --- |
| 知识问答 | 索引 Markdown、TXT、文本型 PDF、部分聊天导出和 Git 提交记录。按来源和时间查找，回看原文及版本变化。 |
| 学习与面试 | 回顾当天的笔记、讨论和练习，从资料出题，结合回答追问、复测。评分反映要点覆盖情况。 |
| 研究与提醒 | 联合检索个人资料和已入库的公开内容，按关键词筛选订阅更新，支持去重和静默时段。 |
| 项目与偏好 | 记录目标、决策和待办。可以回看过去的偏好，也可以验证并撤销一条术语纠正。 |

**运行边界**　工作台的问答由本地规则和模拟角色驱动，可按需分工、补查和暂停恢复。回答以原文摘录为主。模型服务适配器单独提供，默认体验不会调用云端大模型。

**本地数据**　默认数据库 `workspace/evermind.sqlite3` 包含导入的原文及问题，请保存在可信的私人目录。可通过 `EVERMIND_DB` 指定路径。网页仅监听回环地址。`serve` 默认只启动工作台，`serve --watch` 会在运行期间处理到期任务并访问已批准的订阅源。

## 开发与检查

```bash
uv run evermind --help
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

可从 [命令入口](src/evermind/__main__.py) 和 [本地服务装配](src/evermind/desk.py) 开始阅读，或直接查看 [Agent 循环](src/evermind/core/loop.py)、[知识问答](src/evermind/applications/knowledge_hub/) 与 [离线测试](tests/)。
