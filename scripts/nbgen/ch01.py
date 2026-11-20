"""ch01 · 一次 invoke 的真相：图上有几个节点，什么时候退出。

对应教材：docs/langchain-family/langchain_learn/02-ch01-what-invoke-does.md
写作取向：教怎么用（看结构、看步进、看退出条件），不拆源码。
"""

TITLE = "ch01 · 一次 invoke 的真相"
OUT = "ch01-invoke-anatomy"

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

from langchain.agents import create_agent
from langchain.tools import tool
'''

CELLS = [
    ("md", """
# ch01 · 一次 invoke 的真相

## ① 本章你会得到什么

`create_agent` 返回的东西，官方文档只说它是"an agent"。本章把它拆成**可观察的四件事**：

1. 图上到底有几个节点（有工具 / 无工具，差多少）
2. 一次 `invoke` 为什么可能跑**两轮**模型
3. 谁决定"继续循环"还是"退出"（边函数）
4. 怎么在**不打断运行**的情况下，一步一看地观察（`stream` + `updates`）

完成标志：你能不运行就画出"有工具"和"无工具"两张图，并说出它们的差别。

## ①.1 为什么先看结构，再学 API

参数多不是难点，**结构**才是。LangChain v1 把所有能力都挂在这张图上：
middleware 是往图里插节点（ch08），持久化是给每条边存快照（ch06），
结构化输出是给出口加一道校验（ch07）。先认清图，后面每个参数都有位置可放。
"""),

    ("md", """
## ② 环境与依赖

只需要 ch00 预备好的环境。下面这一步会顺带验证端点（不可达会立刻失败，不会跑到一半才炸）。
"""),

    ("code", PREAMBLE + '''
nb.require_ready()
model = nb.make_model()
'''),

    ("md", """
## ③ 符号与变量

| 符号 | 含义 | 本章在哪儿看到 |
|---|---|---|
| $G=(V,E)$ | agent 编出来的有向图 | ⑤.1 的 `graph.nodes` / `graph.edges` |
| $v_{model}$ | 调模型的节点（v1 里节点名是 `"model"`） | ⑤.1 |
| $v_{tools}$ | 执行工具调用的节点 | ⑤.1 |
| $\\delta$ | 边函数：决定下一步走哪 | ⑤.3 的 `stream` 输出顺序 |
| $\\tau$ | 模型产出的 `tool_calls`，非空就继续循环 | ⑤.2 |
| $L$ | `recursion_limit`，循环步数上限（默认 9999） | ⑥.2 破坏实验 |
"""),

    ("md", """
## ④ 原理

### ④.1 图长什么样

```text
START → model ─┬─(tool_calls 非空)─→ tools ─┐
               │                            │
               └─(tool_calls 为空)─→ END     └─→ model（再进一次）
```

- **两个节点**：`model`、`tools`。
- **两条出边**：一条回 `tools`，一条直接到 `END`；判定只看 `tool_calls` 是否为空。
- 所以"一次 invoke"实际是：**模型想调工具 → 工具跑 → 模型看结果再说一遍**。
  这也解释了 ch00 为什么返回 4 条消息。

### ④.2 没有工具时，图会退化

`create_agent(tools=[])` 不是"图里有个空 tools 节点"，而是**根本没有 tools 节点**，
`model` 直接连 `END`。这个差别很实用：你看到一个 agent 的图只有 `model`，
就知道它跑不快也跑不远——它只是一次带提示词的模型调用。

### ④.3 官方锚点

<https://docs.langchain.com/oss/python/langchain/agents>（"Core components" 一节里的循环图；
页面末尾提到默认 `recursion_limit` 是 9999，生产环境要自己调低或用 `ModelCallLimitMiddleware`）。
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 先看有工具的图（零 token）

`create_agent` 只装配不发请求，所以这一步不花钱。`get_graph()` 给出可打印的结构。
"""),

    ("code", '''
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。用户问某地天气时必须调用。"""
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant. 用中文回答。",
)

graph = agent.get_graph()
print("节点：", list(graph.nodes))
print("边：")
for edge in graph.edges:
    print(f"  {edge.source} → {edge.target}" + (f"  [{edge.data}]" if edge.data else ""))
'''),

    ("md", """
### ⑤.2 再看无工具的图：少了一个节点

把 `tools=[]` 传进去，同一个模型、同一段提示词，图却不一样了。
"""),

    ("code", '''
agent_plain = create_agent(
    model=model,
    tools=[],
    system_prompt="You are a helpful assistant. 用中文回答。",
)

nodes_with_tools = set(agent.get_graph().nodes)
nodes_without_tools = set(agent_plain.get_graph().nodes)
print("有工具：", sorted(nodes_with_tools))
print("无工具：", sorted(nodes_without_tools))
print("差集  ：", sorted(nodes_with_tools - nodes_without_tools))

nb.check("tools" in nodes_with_tools, "有工具时图里有 tools 节点")
nb.check("tools" not in nodes_without_tools, "无工具时图里没有 tools 节点（不是空节点，是没有）")
'''),

    ("md", """
### ⑤.3 一步一看：`stream` + `updates`

`invoke` 只给你最终状态，看不见过程。`stream(..., stream_mode="updates")` 每走完一个节点就吐一次，
键是**刚跑完的节点名**——这就是边函数决策的现场记录。
"""),

    ("code", '''
question = "What's the weather in San Francisco?"

print("按步观察（每行一个节点跑完）：")
step = 0
with nb.timer("stream 一次完整循环"):
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="updates",
    ):
        step += 1
        for node_name, update in chunk.items():
            added = update.get("messages", []) if isinstance(update, dict) else []
            added_types = [type(m).__name__ for m in added]
            print(f"  step {step}: 节点 {node_name!r} 产出 {added_types}")

print(f"\\n一共走了 {step} 步。step 数为 1 说明模型没调工具；为 2 说明走了一轮工具。")
'''),

    ("md", """
### ⑤.4 `invoke` 与 `stream` 的关系

`invoke` = 把所有 `updates` 合并成最终状态。用 `stream` 手动合并一遍，得到的东西和 `invoke` 一致：

```text
invoke(input)  ≡  reduce(merge, stream(input, mode="updates"))
```

这不是玄学：**图运行时就是靠 reducer 累加状态的**（ch05 会看到 `add_messages` 怎么加）。
"""),

    ("code", '''
merged = []
for chunk in agent.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
    for _node, update in chunk.items():
        if isinstance(update, dict):
            merged.extend(update.get("messages", []))

result = agent.invoke({"messages": [{"role": "user", "content": question}]})
print("stream 合并后条数：", len(merged))
print("invoke 返回条数  ：", len(result["messages"]))

if len(merged) == len(result["messages"]):
    nb.check(True, "两种观察方式条数一致 —— invoke 就是 stream 的累加")
else:
    print(f"""\\n[WARN] 两次条数不同（{len(merged)} vs {len(result['messages'])}）。
这通常**不是** bug：模型不保证两次调用逐字一致，可能一次调工具、一次直接回答。
等价关系指的是「同一次运行里 invoke = reduce(merge, stream)」，跨运行的条数不必相等。
""")

print("合并后的类型序列：", [type(m).__name__ for m in merged])
nb.hr("最后一次 invoke 的轨迹")
nb.show_messages(result["messages"])
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 结构断言

不看输出也应该能预测：有工具的图必然含 `tools`，无工具的图必然不含。上面已经断言过了。
这里再补一条**能解释 ch00 现象**的断言：4 条消息 = 一次工具循环。
"""),

    ("code", '''
types = [type(m).__name__ for m in result["messages"]]
print("消息类型序列：", types)

expected = ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
if types == expected:
    nb.check(True, "轨迹正好是人类问 → AI 要工具 → 工具结果 → AI 总结（一次循环的教科书形态）")
else:
    print(f"[WARN] 实际序列与教科书形态不同：{types}")
    print("       常见原因：模型决定不调工具（1 次模型调用就结束），或调了两次工具（多条 ToolMessage）。")
    print("       这不影响结论：**步数 = 循环次数**，工具多调一次就多两步。")
'''),

    ("md", """
### ⑥.2 破坏实验：把循环上限拧到 2

`recursion_limit` 是图运行时的硬闸门（默认 9999）。拧小它会怎样？
**先预测：** 报错 / 静默截断 / 照常跑完？

这个实验会消耗 1–2 次模型调用（约 30 秒），因为闸门要到第 3 步才触发。
"""),

    ("code", '''
from langgraph.errors import GraphRecursionError

try:
    out = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 2},
    )
    print("没报错，返回了", len(out["messages"]), "条消息（说明 2 步内就结束了）")
except GraphRecursionError as exc:
    print("✅ 如预期被闸门拦住：", type(exc).__name__)
    print("   错误摘要：", str(exc).splitlines()[0][:180])

print("""
结论与用法：
- 闸门报的是 GraphRecursionError，不是超时——说明 agent 在**原地打转**，而不是网络慢。
- 生产上两种设法：invoke 时传 config={"recursion_limit": N}，或装配时挂 ModelCallLimitMiddleware。
- 别把 limit 拧到很小来"省钱"：被截断的那次运行会把半截状态留在 checkpoint 里（ch06 有实验）。
""")
'''),

    ("md", """
### ⑥.3 Mermaid 图：贴进笔记里

`get_graph().draw_mermaid()` 输出的是纯文本，可以直接粘到支持 Mermaid 的编辑器/文档里，
也可以给团队 review 时当"这个 agent 长什么样"的证据。
"""),

    ("code", '''
print("有工具的 agent：")
print(agent.get_graph().draw_mermaid())
print("\\n无工具的 agent：")
print(agent_plain.get_graph().draw_mermaid())
'''),

    ("md", """
### ⑥.4 认知修正（自己填）

```text
我原本以为：
实际上是：
证据（哪个 cell 的哪行输出）：
```

### ⑥.5 排错表

| 现象 | 原因 | 处理 |
|---|---|---|
| `graph.nodes` 里没有 `tools` | 你传的是 `tools=[]` | 传真实工具列表 |
| `stream` 只出 1 步 | 模型没调工具 | 看 ch04：工具描述要写"什么时候用" |
| `GraphRecursionError` | 循环没退出 | 检查工具是否总返回同一结果、模型是否反复重试 |
| 节点名不是 `"agent"` | v1 已改名 | 现在叫 `"model"`，配套节点是 `"tools"` |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：agent 就是一张 `model ↔ tools` 的图，退出条件只看 `tool_calls` 是否为空；
`invoke` 是 `stream(updates)` 的合并结果。

**下一章**（ch02）把镜头推进到消息内部：`content` 的三种形态、`tool_calls` 与 `invalid_tool_calls` 的区别、
以及 `ToolMessage.tool_call_id` 为什么必须配对——这个配对断了，图会直接报错。

**三问**：

1. 为什么无工具时图里没有 `tools` 节点，而不是有个空节点？（④.2）
2. `recursion_limit=2` 为什么报 `GraphRecursionError` 而不是超时？（⑥.2）
3. 如果模型一次要求调两个工具，`stream` 会出几步？（提示：一个节点跑完算一步）
"""),
]
