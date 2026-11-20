"""ch08 · Middleware：钩子地图与三个立刻能用的内置件。

对应教材：docs/langchain-family/langchain_learn/09-ch08-middleware-hooks.md
写作取向：教怎么用（顺序怎么记、装饰器怎么写、内置件怎么选），不拆源码。
"""

TITLE = "ch08 · Middleware"
OUT = "ch08-middleware"

PREAMBLE = '''
import sys
from pathlib import Path

for _p in [Path.cwd(), *Path.cwd().parents]:
    if (_p / "_nb_common.py").exists():
        sys.path.insert(0, str(_p))
        break
    if (_p / "notebooks" / "_nb_common.py").exists():
        sys.path.insert(0, str(_p / "notebooks"))
        break
else:
    raise RuntimeError("找不到 _nb_common.py，请从仓库根目录或 notebooks/langchain 下打开本 notebook")

import _nb_common as nb

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    after_model,
    before_model,
)
from langchain.tools import tool
'''

CELLS = [
    ("md", """
# ch08 · Middleware

## ① 本章你会得到什么

中间件是 v1 里**唯一**受支持的"插手 agent 行为"的方式。本章给你三样东西：

1. **一张顺序图**：6 个钩子到底按什么顺序跑（亲手打日志验证，不背文档）
2. **两种写法**：类 `AgentMiddleware` 子类 与 `@before_model` / `@after_model` 装饰器
3. **三个内置件**：`ModelCallLimitMiddleware`（防死循环）、`ModelRetryMiddleware`（抗抖动）、
   `SummarizationMiddleware`（压历史）——本章至少跑通一个

完成标志：你能说出 `before_model` 和 `wrap_model_call` 的**分工差别**，并知道什么时候该用哪个。

## ①.1 六个钩子一页纸

```text
before_agent ─┐
              ├─ before_model ──▶ [模型调用] ── after_model ──▶ (要不要调工具)
              │        ▲                                        │
              │        └──────────── 循环 ─────────────────────┘
after_agent  ─┘
wrap_model_call：把"模型调用"整个包起来（可重试、可短路、可改请求）
wrap_tool_call ：把"工具调用"整个包起来（可重试、可拦截、可换结果）
```

记忆法：**before 正序、after 逆序、wrap 洋葱**（列表里第一个最外层）。

## ①.2 官方锚点

<https://docs.langchain.com/oss/python/langchain/middleware>
"""),

    ("md", """
## ② 环境与依赖
"""),

    ("code", PREAMBLE + '''
nb.require_ready()
model = nb.make_model()
'''),

    ("md", """
## ③ 符号与变量

| 符号 | 含义 |
|---|---|
| $\\mu_1..\\mu_n$ | 按 `middleware=[...]` 顺序排列的中间件列表 |
| $\\text{state}$ | 当前 agent state（`before_*`/`after_*` 拿到的参数） |
| $\\text{request}$ | `ModelRequest`：`wrap_model_call` 收到的"这次要发的请求" |
| $\\text{handler}$ | `wrap_model_call` 的下一层；调它才继续往下走 |
| $\\text{jump\\_to}$ | `after_model` 的返回里可带 `{"jump_to": "end"}`，提前收尾 |
"""),

    ("md", """
## ④ 原理

### ④.1 `before_model` 与 `wrap_model_call` 的分工

| | `before_model` | `wrap_model_call` |
|---|---|---|
| 拿到什么 | `state`, `runtime` | `request`, `handler` |
| 能改什么 | 返回 **state 的增量**（改消息、加字段） | 改 `request`（换模型、改消息）、决定**调不调** `handler` |
| 典型用途 | 注入上下文、裁剪历史 | 重试、降级、计时、缓存、短路 |

一句话：**要改 state 用 before/after；要控制"调不调、调几次"用 wrap**。

### ④.2 为什么顺序是"正序 / 逆序 / 洋葱"

因为 before 系列是"进门"，after 系列是"出门"，wrap 是"套娃"：

```text
middleware=[A, B]
before:  A → B        （进门，先 A 后 B）
after:   B → A        （出门，后进先出）
wrap:    A( B( model ) )   （A 最外层）
```

### ④.3 内置件怎么选

| 内置件 | 解决什么 | 关键参数 |
|---|---|---|
| `ModelCallLimitMiddleware` | 模型调用次数失控（死循环） | `run_limit` / `thread_limit` / `exit_behavior` |
| `ModelRetryMiddleware` | 端点偶发 5xx / 超时 | `max_retries` / `initial_delay` / `on_failure` |
| `ToolRetryMiddleware` | 工具偶发失败 | 同上 |
| `SummarizationMiddleware` | 历史太长 | `trigger` / `keep` |
| `HumanInTheLoopMiddleware` | 危险工具要人批准 | `interrupt_on` |
| `PIIMiddleware` | 敏感信息脱敏 | 模式开关 |
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 亲手打出执行顺序（这是本章的核心证据）

挂两个中间件，每个钩子都打印一行。**不要背文档，看输出。**
这次要 1 次模型请求。
"""),

    ("code", '''
trace: list[str] = []


def make_tracer(tag: str) -> AgentMiddleware:
    """造一个"只打日志"的中间件。

    为什么用工厂生成两个**不同的类**，而不是一个类的两个实例：
    v1 会拒绝同一中间件类挂两次（`Please remove duplicate middleware instances`），
    也就是说**中间件的身份按类型算**。这本身就是一条要记住的规矩。
    """

    class Tracer(AgentMiddleware):
        def before_agent(self, state, runtime):  # noqa: ANN001
            trace.append(f"{tag}.before_agent")
            return None

        def before_model(self, state, runtime):  # noqa: ANN001
            trace.append(f"{tag}.before_model")
            return None

        def after_model(self, state, runtime):  # noqa: ANN001
            trace.append(f"{tag}.after_model")
            return None

        def wrap_model_call(self, request, handler):  # noqa: ANN001
            trace.append(f"{tag}.wrap.in")
            response = handler(request)
            trace.append(f"{tag}.wrap.out")
            return response

        def after_agent(self, state, runtime):  # noqa: ANN001
            trace.append(f"{tag}.after_agent")
            return None

    Tracer.__name__ = f"Tracer{tag}"
    Tracer.__qualname__ = f"Tracer{tag}"
    return Tracer()


agent_trace = create_agent(
    model=model,
    tools=[],
    middleware=[make_tracer("A"), make_tracer("B")],
    system_prompt="用中文回答，一句话。",
)

with nb.timer("带两个 tracer 的一轮"):
    agent_trace.invoke({"messages": [{"role": "user", "content": "说一句你好。"}]})

for i, step in enumerate(trace, 1):
    print(f"{i:>2}. {step}")
'''),

    ("md", """
### ⑤.2 把"顺序"变成断言

输出可能因版本细节略有差异，但下面三条**方向性结论**必须成立（来自 ④.2）。

如果这里报错，不要改断言——去读你的输出，说明你对顺序的理解需要修正，这正是本章的价值。
"""),

    ("code", '''
seq = trace
print("完整序列：", seq)

nb.check(seq.index("A.before_model") < seq.index("B.before_model"), "before 系列：A 先于 B（正序）")
nb.check(seq.index("B.after_model") < seq.index("A.after_model"), "after 系列：B 先于 A（逆序）")

wrap_in = [s for s in seq if s.endswith("wrap.in")]
wrap_out = [s for s in seq if s.endswith("wrap.out")]
print("wrap 进门顺序：", wrap_in)
print("wrap 出门顺序：", wrap_out)
if wrap_in[:2] == ["A.wrap.in", "B.wrap.in"] and wrap_out[:2] == ["B.wrap.out", "A.wrap.out"]:
    nb.check(True, "wrap 是洋葱：A 最外层（先进、后出）")
else:
    print("[WARN] wrap 顺序与预期不同，记录实际值到你的笔记里（版本可能调整了嵌套点）。")
'''),

    ("md", """
### ⑤.3 装饰器写法：三行搞定一个钩子

类写法适合"多个钩子 + 状态"，装饰器适合"就加一行日志/一次校验"。功能等价。
"""),

    ("code", '''
events: list[str] = []


@before_model
def log_before(state, runtime):  # noqa: ANN001
    last = state["messages"][-1] if state["messages"] else None
    events.append(f"喂给模型 {len(state['messages'])} 条消息，最后一条是 {type(last).__name__}")
    return None


@after_model
def log_after(state, runtime):  # noqa: ANN001
    last = state["messages"][-1] if state["messages"] else None
    events.append(f"模型回了 {type(last).__name__}，tool_calls={bool(getattr(last, 'tool_calls', None))}")
    return None


agent_deco = create_agent(
    model=model,
    tools=[],
    middleware=[log_before, log_after],
    system_prompt="用中文回答，一句话。",
)

with nb.timer("装饰器版"):
    agent_deco.invoke({"messages": [{"role": "user", "content": "再说一句。"}]})

for e in events:
    print(" ·", e)
nb.check(len(events) >= 2, "装饰器钩子被调用了（before 与 after 各至少一次）")
'''),

    ("md", """
### ⑤.4 内置件：`ModelCallLimitMiddleware` 防死循环

小模型配工具最容易出的问题：**反复调同一个工具**。`run_limit` 给它一个硬上限。
这次要 1–2 次模型请求（取决于模型行为）。
"""),

    ("code", '''
@tool
def slow_lookup(q: str) -> str:
    """查询资料。每次调用都返回相同内容。"""
    return "资料：Aurora 是一个项目的代号。"


agent_limited = create_agent(
    model=model,
    tools=[slow_lookup],
    middleware=[ModelCallLimitMiddleware(run_limit=1, exit_behavior="end")],
    system_prompt="你是助手。需要用工具时调用工具；拿到结果就直接回答。用中文。",
)

with nb.timer("run_limit=1"):
    out_limited = agent_limited.invoke({"messages": [{"role": "user", "content": "Aurora 是什么？"}]})

nb.show_messages(out_limited["messages"])
model_calls = sum(1 for m in out_limited["messages"] if type(m).__name__ == "AIMessage")
print("本轮 AIMessage 条数（≈ 模型调用次数）：", model_calls)
if model_calls <= 1:
    nb.check(True, "run_limit=1 生效：模型只被调用了一次就收尾")
else:
    print("[WARN] 调用次数超过 1：可能这次没触发工具循环（run_limit 只在有循环时显形）。")
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 破坏实验：在 `after_model` 里强行 `jump_to="end"`

**先预测：** 模型已经输出了 `tool_calls`，但中间件说"到此为止"——工具会被执行吗？最后的消息是什么类型？

这是理解"谁在控制循环"的关键实验。
"""),

    ("code", '''
@tool
def must_be_called(x: str) -> str:
    """必须被调用的工具。"""
    return f"工具真的执行了：{x}"


@after_model
def stop_after_model(state, runtime):  # noqa: ANN001
    last = state["messages"][-1] if state["messages"] else None
    if getattr(last, "tool_calls", None):
        return {"jump_to": "end"}
    return None


agent_jump = create_agent(
    model=model,
    tools=[must_be_called],
    middleware=[stop_after_model],
    system_prompt="你必须调用工具 must_be_called。用中文回答。",
)

with nb.timer("jump_to=end"):
    out_jump = agent_jump.invoke({"messages": [{"role": "user", "content": "调用 must_be_called，参数 x=hello。"}]})

nb.show_messages(out_jump["messages"])
tool_msgs = [m for m in out_jump["messages"] if type(m).__name__ == "ToolMessage"]
aim = [m for m in out_jump["messages"] if type(m).__name__ == "AIMessage"]

if aim and getattr(aim[-1], "tool_calls", None) and not tool_msgs:
    nb.check(True, "模型要调工具，但 jump_to=end 让循环提前结束 —— 工具**没被执行**")
elif tool_msgs:
    print("[WARN] 工具执行了：说明这次 after_model 没拿到 tool_calls（或 jump 未生效）。")
    print("       记录实际顺序，这对理解'中间件能不能拦住工具调用'同样有用。")
else:
    print("[WARN] 模型这次没调工具，换一句更强的指令再试一次。")
'''),

    ("md", """
### ⑥.2 认知修正（自己填）

```text
我原本以为：
实际上是：
证据（哪个 cell 的哪行输出）：
```

### ⑥.3 排错表

| 现象 | 原因 | 处理 |
|---|---|---|
| 中间件没被调用 | 覆盖了方法但签名不对（少了 `runtime`） | 按 ⑤.1 的签名写 |
| `Please remove duplicate middleware instances` | 同一个中间件**类**挂了两份 | 一个类只能挂一次；要多份就生成不同子类（⑤.1 的工厂写法） |
| `AttributeError` 改 `ModelRequest` | 它不可变 | 用 `request.override(...)` 造新的 |
| 钩子顺序和想象相反 | after 是逆序 | 记住"进门正序、出门逆序" |
| `jump_to` 不生效 | 没在 `after_model` 返回、或值写错 | 只允许 `end` / `tools` / `model` |
| 模型无限调工具 | 没有上限 | 挂 `ModelCallLimitMiddleware` |
| 端点偶发失败整轮崩 | 没有重试 | 挂 `ModelRetryMiddleware(max_retries=2)` |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：中间件是唯一受支持的插手方式；**before/after 改 state，wrap 控制调用**；
顺序是"进门正序、出门逆序、wrap 洋葱"；生产上至少挂 `ModelCallLimitMiddleware` 与 `ModelRetryMiddleware`。

到这里 Part I 的 ch00–ch08 走完了。你已经具备：
装配 agent → 看懂消息 → 配模型 → 写工具 → 懂状态 → 会持久化 → 会结构化输出 → 会插手循环。

**接下来推荐路线**（对应教材 Part II）：

1. **流式**（ch10）：`stream(stream_mode="messages")` 做打字机效果
2. **人在环**（ch14）：`HumanInTheLoopMiddleware` + `interrupt` 批准危险工具
3. **多智能体**（ch15）：subgraph / handoff 四形态
4. **RAG 与 MCP**（ch16/ch17）：把外部知识、外部工具接进来

**三问**：

1. `before_model` 能改的东西，`wrap_model_call` 能不能改？反过来呢？（④.1）
2. 三个中间件 `[A, B]` 的 after 谁先跑？（④.2 / ⑤.2）
3. 你的生产 agent 最该先挂哪个内置中间件？为什么？（④.3）
"""),
]
