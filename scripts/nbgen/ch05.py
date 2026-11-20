"""ch05 · State 与 Reducer：追加而不是覆盖。

对应教材：docs/langchain-family/langchain_learn/06-ch05-state-and-reducer.md
写作取向：教怎么用（读懂 AgentState、写对 reducer、在工具里读 state），不拆源码。
"""

TITLE = "ch05 · State 与 Reducer"
OUT = "ch05-state-and-reducer"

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

from typing import Annotated, TypedDict

from langchain.agents import AgentState, create_agent
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import ToolRuntime, tool
from langgraph.graph.message import add_messages
'''

CELLS = [
    ("md", """
# ch05 · State 与 Reducer

## ① 本章你会得到什么

前四章都在"单轮"里打转：一次请求、一次回答。真正的 agent 会**多轮、多节点**，状态必须能累加。
本章回答三个具体问题：

1. `messages` 为什么每次都是"追加"，而不是被最后一次覆盖？
2. `state_schema=` 传进去，是**扩展** `AgentState` 还是**替换**它？
3. 自己加一个字段（比如 `user_name`），工具里怎么读出来？

完成标志：你能手写 `Annotated[list, add_messages]` 这类声明，并说清"没有 reducer 会怎样"。

## ①.1 一句话版本

**节点只返回"增量"，框架用 reducer 把增量合并进全局 state。**
没有 reducer 的字段 = 后写覆盖先写（这几乎总是 bug）。

## ①.2 官方锚点

<https://docs.langchain.com/oss/python/langchain/short-term-memory>（state 与 messages 一节）
"""),

    ("md", """
## ② 环境与依赖

本章 ⑤.1–⑤.3 **零 token**（纯数据结构），只有 ⑤.4 和 ⑥.1 要调模型。
"""),

    ("code", PREAMBLE + '''
nb.require_ready()
model = nb.make_model()
'''),

    ("md", """
## ③ 符号与变量

| 符号 | 含义 |
|---|---|
| $S$ | 全局 state（一个 dict，整张图共享） |
| $u_i$ | 节点 $i$ 返回的**增量**（只含它改的键） |
| $r_k$ | 键 $k$ 的 reducer |
| $S' = \\bigcup_k (S_k \\oplus_{r_k} u_k)$ | 合并规则：每个键按自己的 reducer 合并 |
| `Annotated[T, r]` | "这个键类型是 T，合并用 r"的声明方式 |
| `add_messages` | LangGraph 内置 reducer：追加 + 按 `id` 覆盖 |
"""),

    ("md", """
## ④ 原理

### ④.1 为什么必须有 reducer

```text
初始:   S = {messages: [H1]}
model 节点返回: {messages: [A1]}      ← 只返回"我新增的消息"
没有 reducer: S.messages = [A1]        ← H1 被覆盖，历史没了
有 add_messages: S.messages = [H1, A1] ← 正确
```

所以 reducer 不是"优化"，是**正确性**。`AgentState` 里 `messages` 已经带好了 `add_messages`。

### ④.2 `add_messages` 干两件事

1. **追加**：新消息接到末尾
2. **按 id 覆盖（upsert）**：新消息 `id` 与已有相同 → 替换那一条（流式输出、消息修正都靠它）

这也是为什么流式时你能看到"最后一条 AI 消息在变长"，而不是"多出好几条"。

### ④.3 `state_schema` 是**替换**语义

`create_agent(state_schema=MyState)` 要求 `MyState` **继承** `AgentState`（而不是随便一个 TypedDict），
这样 `messages` 的 reducer 才还在。继承后你加的字段默认**没有 reducer**（覆盖语义），
要用 `Annotated[T, reducer]` 显式声明。
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 `add_messages` 的两个行为（零 token）

不跑模型，直接调用 reducer。这是理解全局 state 的最短路径。
"""),

    ("code", '''
h1 = HumanMessage("第一句", id="m1")
h2 = HumanMessage("第二句", id="m2")
a1_v1 = AIMessage("回答 v1", id="a1")
a1_v2 = AIMessage("回答 v2（修订）", id="a1")

appended = add_messages([h1], [h2])
upserted = add_messages([h1, a1_v1], [a1_v2])

print("追加后：", [(m.id, m.content) for m in appended])
print("同 id：", [(m.id, m.content) for m in upserted])

nb.check(len(appended) == 2, "追加：条数 1 → 2")
nb.check(len(upserted) == 2, "同 id 不新增（条数不变）")
nb.check(upserted[-1].content == "回答 v2（修订）", "同 id 是**覆盖**，不是追加")
'''),

    ("md", """
### ⑤.2 自己写一个 reducer（零 token）

`operator.add` 是最直观的 reducer：把两次的列表接起来。它和 `add_messages` 的区别只是
**后者还处理 id 覆盖**。理解这一点，你就理解所有 reducer。
"""),

    ("code", '''
import operator


class Bag(TypedDict):
    items: Annotated[list, operator.add]


print("operator.add([1],[2]) =", operator.add([1], [2]))

# 模拟两次节点返回
state_items: list = []
for delta in ([1, 2], [3]):
    state_items = operator.add(state_items, delta)
    print("合并后：", state_items)

nb.check(state_items == [1, 2, 3], "reducer 逐次把增量接进全局 state")

print("""
对比：如果 Bag.items 写成 `items: list`（没有 Annotated），第二次返回会把 [1,2] 整段覆盖掉。
这正是 ⑥.1 要演示的事故。
""")
'''),

    ("md", """
### ⑤.3 看 `AgentState` 到底有什么

把内置 state 的结构打出来——只有一个 `messages`，且带着 `add_messages`。
"""),

    ("code", '''
print("AgentState 注解：")
for key, annotation in AgentState.__annotations__.items():
    print(f"  {key}: {annotation}")

print("\\n对比：我们自己加的字段（下面 ⑤.4 用）")
print("  user_name: str          → 覆盖语义（默认）")
print("  counter:   Annotated[int, operator.add] → 累加语义")
'''),

    ("md", """
### ⑤.4 加一个字段，并在工具里读出来

v1 里工具读 state 的统一入口是 `ToolRuntime`：给工具加一个 `runtime: ToolRuntime` 参数，
框架会自动注入（模型看不到它，也不会让你在 schema 里填）。

下面这次调用会花 1 次模型请求（约 20 秒）。
"""),

    ("code", '''
class MyState(AgentState):
    user_name: str
    counter: Annotated[int, operator.add]


@tool
def whoami(runtime: ToolRuntime) -> str:
    """返回当前会话的用户名。用户问"我是谁"时必须调用。"""
    return f"当前用户是 {runtime.state.get('user_name', '未知')}"


agent_state = create_agent(
    model=model,
    tools=[whoami],
    state_schema=MyState,
    system_prompt="你是助手。用户问身份时必须调用工具。用中文回答。",
)

with nb.timer("带自定义 state 的一轮"):
    out = agent_state.invoke(
        {"messages": [{"role": "user", "content": "我是谁？"}], "user_name": "Alice"}
    )

nb.show_messages(out["messages"])
tool_texts = [nb.text_of(m) for m in out["messages"] if type(m).__name__ == "ToolMessage"]
print("工具读到的 state：", tool_texts)

if tool_texts and "Alice" in tool_texts[0]:
    nb.check(True, "工具通过 ToolRuntime 读到了 state 里的 user_name")
else:
    print("[WARN] 工具没被调用或没读到值：检查 whoami 的 docstring 是否写清触发条件。")
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 破坏实验：把 `messages` 的 reducer 拿掉

**先预测：** 一轮工具调用里，模型还能看到自己刚才要调工具、以及工具返回的结果吗？

`BadState` 把 `messages` 重新声明为裸 `list`（丢掉 `add_messages`）。这不是"更简单"，
而是把累加变覆盖——工具循环会立刻塌。
"""),

    ("code", '''
class BadState(AgentState):
    messages: list  # ← 故意的：没有 add_messages


@tool
def get_weather(city: str) -> str:
    """查询城市天气。"""
    return f"{city}: sunny, 22C"


agent_bad = create_agent(
    model=model,
    tools=[get_weather],
    state_schema=BadState,
    system_prompt="用中文回答。需要天气时必须调用工具。",
)

try:
    with nb.timer("reducer 丢失"):
        out = agent_bad.invoke({"messages": [{"role": "user", "content": "旧金山天气怎么样？"}]})
    msgs = out["messages"]
    print("消息条数：", len(msgs))
    for m in msgs:
        print(f"  - {type(m).__name__}: {nb.brief(m, 90)}")
    print("""
观察点：条数明显少于 4，说明历史被覆盖了。
即使这一轮没报错，模型也**看不到自己上一步的 tool_call 和工具结果**——
它只能瞎猜，或者重复调用工具。
""")
except Exception as exc:  # noqa: BLE001
    print("✅ 直接报错（意料之中）：", type(exc).__name__)
    print("   摘要：", str(exc).splitlines()[0][:200])
    print("""
报错信息里通常会出现 "tool_call_id" 或 "does not have a response" 一类字眼——
因为框架发现有人要调工具，但 state 里找不到对应的结果消息。
""")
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
| 模型"失忆" | 自定义 state 覆盖了 `messages` | 继承 `AgentState`，别重声明 `messages` |
| 自定义字段总是最后一个值 | 没写 reducer | `Annotated[T, reducer]` |
| 工具里拿不到 state | 没用 `ToolRuntime` 注入 | 加 `runtime: ToolRuntime` 参数 |
| 消息条数越跑越少 | 某处 `return {"messages": [...]}` 覆盖 | 检查是否漏了 reducer / 用了错 schema |
| `KeyError: 'user_name'` | invoke 时没传该键 | 初始 state 里给默认值或传进去 |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：state 是按**键**合并的 dict，每个键靠自己的 reducer 决定"追加还是覆盖"；
`AgentState` 只预置了 `messages`；`state_schema` 是替换语义，所以要继承而不是重写。

**下一章**（ch06）把 state 存起来：`thread_id` 是什么、内存 checkpointer 能做与不能做、
以及"换一个 thread_id 就失忆"这个最容易被当成 bug 的行为。

**三问**：

1. 没有 reducer 的字段，两次写入之后留下哪个？（④.1）
2. `add_messages` 除了追加还做了什么？（④.2 / ⑤.1）
3. 工具怎么读到 `user_name`？（⑤.4）
"""),
]
