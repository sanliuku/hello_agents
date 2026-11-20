"""ch06 · 会话持久化：thread_id 与 checkpointer。

对应教材：docs/langchain-family/langchain_learn/07-ch06-checkpoint-and-thread.md
写作取向：教怎么用（怎么开、怎么用对、怎么排查失忆），不拆源码。
"""

TITLE = "ch06 · 会话持久化"
OUT = "ch06-persistence"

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
from langgraph.checkpoint.memory import InMemorySaver
'''

CELLS = [
    ("md", """
# ch06 · 会话持久化

## ① 本章你会得到什么

前五章的 agent 都是"一次性"的：进程结束，记忆归零。要让它记得上一轮，只差两样东西：

1. `checkpointer`：把每一步的 state **存下来**
2. `thread_id`：告诉它"这次接着哪条线聊"

本章你会亲手做出下面三件事，并各拿到一个**可断言的证据**：

| 实验 | 期望结果 |
|---|---|
| 同一个 `thread_id` 聊两轮 | 第二轮**只传新消息**，模型仍知道第一轮 |
| 换一个 `thread_id` | 立刻"失忆"——不是 bug，是设计 |
| 换一个新的 saver | 同样失忆（存储实例换了） |

## ①.1 为什么这不是"锦上添花"

模型本身**无状态**（ch03 ④.2）。所谓"多轮"，永远是"这次请求把历史一起发过去"。
checkpointer 的价值就是**替你把历史存好、下次自动拼进请求**——顺便给你一份可回溯的快照。

## ①.2 官方锚点

<https://docs.langchain.com/oss/python/langchain/short-term-memory>
"""),

    ("md", """
## ② 环境与依赖

本章用 `InMemorySaver`（进程内）。它的三个"不能"要知道：

- 进程结束就没了 → 生产要换 `SqliteSaver` / `PostgresSaver`
- 不能跨进程共享
- 不会自动清理（长期跑会涨内存）

但**用法与生产版完全一致**，所以教学用它。
"""),

    ("code", PREAMBLE + '''
nb.require_ready()
model = nb.make_model()
'''),

    ("md", """
## ③ 符号与变量

| 符号 | 含义 |
|---|---|
| $K$ | 会话主键：`thread_id`（通常再套一层 user/tenant） |
| $S_t$ | 第 $t$ 步之后的 state 快照（= 一个 checkpoint） |
| $C$ | checkpointer 实例（决定存哪里） |
| `config` | 每次调用都要带的运行配置：`{"configurable": {"thread_id": K}}` |
"""),

    ("md", """
## ④ 原理

### ④.1 一次 invoke 内部发生了什么

```text
invoke(input, config={thread_id: K})
   ↓ ① 从 checkpointer 读 K 的最新快照 → 得到旧 state
   ↓ ② 把 input 里的 messages **合并**进旧 state（reducer 干活，ch05）
   ↓ ③ 跑图，每走完一个节点就写一份新快照（带 checkpoint_id）
   ↓ ④ 返回最终 state（含全部历史）
```

**②是关键**：所以你第二轮回 `"我刚才说了什么？"` 时**不需要**自己拼历史，
只传这一句新消息即可。

### ④.2 为什么"换 thread_id 就失忆"

`thread_id` 就是存储的主键。换 key = 查一个不存在的记录 = 空 state。
这一条能解释 90% 的"我的 agent 忘记上文了"。

### ④.3 内存版与生产版的唯一区别

| | InMemorySaver | Sqlite/Postgres Saver |
|---|---|---|
| 存哪 | 进程内存 dict | 数据库表 |
| 重启后 | 丢 | 留 |
| API | 完全一样 | 完全一样 |

教学用内存版足够；**换实现不用改业务代码**——这是它设计得好的地方。
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 开一个带记忆的 agent

注意两处：装配时传 `checkpointer=`，调用时传 `config=`。少一个都不行。
"""),

    ("code", '''
@tool
def remember(fact: str) -> str:
    """记录用户告诉你的一个事实。用户说"记住…"时必须调用。"""
    return f"已记录：{fact}"


checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[remember],
    checkpointer=checkpointer,
    system_prompt="你是助手，用中文回答，回答简短。",
)

config_a = {"configurable": {"thread_id": "thread-A"}}

with nb.timer("第 1 轮"):
    r1 = agent.invoke({"messages": [{"role": "user", "content": "记住：我的项目叫 Aurora。"}]}, config_a)

print("第 1 轮消息数：", len(r1["messages"]))
nb.show_messages(r1["messages"])
'''),

    ("md", """
### ⑤.2 第二轮：只传新消息，看它记不记得

这是全章最值钱的一次调用。**注意输入只有一个 `HumanMessage`**——历史是 checkpointer 补的。
"""),

    ("code", '''
with nb.timer("第 2 轮（只传新消息）"):
    r2 = agent.invoke({"messages": [{"role": "user", "content": "我的项目叫什么？"}]}, config_a)

print("第 2 轮消息数：", len(r2["messages"]), "（比第 1 轮多，说明是追加）")
print("最后一条回答：", nb.brief(r2["messages"][-1], 160))

answer = nb.text_of(r2["messages"][-1])
if "Aurora" in answer or "aurora" in answer.lower():
    nb.check(True, "模型答出了第一轮的信息 —— checkpointer 生效")
else:
    print("[WARN] 没答出 Aurora。检查：两轮是不是用了同一个 config？第 2 轮输入里有没有被你自己拼了历史？")
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 破坏实验 A：换一个 `thread_id`

**先预测：** 同一个 agent、同一个 checkpointer，只是 `thread_id` 换了，它还记得 Aurora 吗？
"""),

    ("code", '''
config_b = {"configurable": {"thread_id": "thread-B"}}

with nb.timer("换 thread_id"):
    r3 = agent.invoke({"messages": [{"role": "user", "content": "我的项目叫什么？"}]}, config_b)

print("新线程消息数：", len(r3["messages"]), "（只有 1 问 1 答 → 失忆）")
print("回答：", nb.brief(r3["messages"][-1], 120))

nb.check(len(r3["messages"]) <= 2, "换了 thread_id 之后是全新会话（历史不会跨线程）")
print("""
结论：**thread_id 就是"会话"的物理边界**。多用户/多标签页/多任务 → 必须用不同的 id，
否则用户 A 会看到用户 B 的历史。
""")
'''),

    ("md", """
### ⑥.2 破坏实验 B：换一个新的 saver

同一个 `thread_id`，但换了一个全新的 `InMemorySaver` 实例。**先预测：** 还能接上吗？
"""),

    ("code", '''
fresh_checkpointer = InMemorySaver()   # 新的实例 = 新的空存储
agent_fresh = create_agent(
    model=model,
    tools=[remember],
    checkpointer=fresh_checkpointer,
    system_prompt="你是助手，用中文回答，回答简短。",
)

with nb.timer("换 saver，同 thread_id"):
    r4 = agent_fresh.invoke({"messages": [{"role": "user", "content": "我的项目叫什么？"}]}, config_a)

print("消息数：", len(r4["messages"]))
print("回答：", nb.brief(r4["messages"][-1], 120))
nb.check(len(r4["messages"]) <= 2, "换 saver 实例同样失忆（记忆跟着存储走，不跟着 agent 走）")
'''),

    ("md", """
### ⑥.3 看快照：state 里到底存了什么

checkpointer 不只存"最后的 state"，而是**每一步一份快照**。用它做审计、回放、时间旅行。
"""),

    ("code", '''
try:
    snapshot = agent.get_state(config_a)
    values = snapshot.values
    print("快照里的键：", list(values))
    print("消息条数  ：", len(values.get("messages", [])))
    print("元信息    ：", {k: v for k, v in (snapshot.metadata or {}).items() if k in {"step", "source", "writes"}})

    history = list(agent.get_state_history(config_a))
    print(f"\\n一共 {len(history)} 份历史快照（每走一个节点一份）")
    for item in history[:4]:
        meta = item.metadata or {}
        print(f"  step={meta.get('step')} source={meta.get('source')} 消息数={len(item.values.get('messages', []))}")
except Exception as exc:  # noqa: BLE001 - 版本差异不该挡住主线
    print("[WARN] 当前版本没有提供 get_state/get_state_history：", type(exc).__name__, str(exc)[:120])
    print("       这不影响持久化本身；只影响「看快照」这一节的演示。")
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
| 第二轮失忆 | 没传 `config`，或 `thread_id` 变了 | 两次调用用同一个 config |
| 报 `checkpointer` 相关错 | 装配时忘传 | `create_agent(..., checkpointer=saver)` |
| 历史重复 | 你自己又把旧 messages 拼进了 input | 只传新消息 |
| 重启后全丢 | 用的 `InMemorySaver` | 换 Sqlite/Postgres saver |
| 内存一直涨 | 内存 saver 不清理 | 定期清理或换持久化 saver |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：记忆 = `checkpointer`（存哪）+ `thread_id`（哪条线）；
输入只传**新增**消息，历史由 checkpointer 自动补；换 id 或换 saver 都会"失忆"，且这是正确行为。

**下一章**（ch07）让模型**返回结构化数据**：`response_format` 的两种策略、为什么它本质上是
"偷偷加了一个工具"，以及校验失败时会发生什么。

**三问**：

1. 第 2 轮为什么不需要自己拼历史？（④.1）
2. 换 `thread_id` 失忆，是 bug 还是设计？举一个它救你的场景。（④.2 / ⑥.1）
3. `InMemorySaver` 换成 `SqliteSaver`，业务代码要改吗？（④.3）
"""),
]
