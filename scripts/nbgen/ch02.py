"""ch02 · Message 解剖：四种消息、三种 content 形态、一个配对规则。

对应教材：docs/langchain-family/langchain_learn/03-ch02-message-anatomy.md
写作取向：教怎么用（怎么构造、怎么读、各字段从哪来），不拆源码。
"""

TITLE = "ch02 · Message 解剖"
OUT = "ch02-messages"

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
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
'''

CELLS = [
    ("md", """
# ch02 · Message 解剖

## ① 本章你会得到什么

消息是这个框架的**唯一货币**：输入是消息、状态是消息、工具结果也是消息。本章把它拆干净：

1. 四种消息各自带哪些字段（哪些是给模型看的，哪些是给框架用的）
2. `content` 的三种形态，以及 `content_blocks` 为什么是"归一化视图"
3. `tool_calls` 与 `invalid_tool_calls`：模型吐出坏 JSON 时框架怎么处理
4. **配对规则**：`ToolMessage.tool_call_id` 必须等于 `AIMessage.tool_calls[i].id`——断了会怎样

完成标志：上面四条你都能**手写代码复现**，不用跑模型。

## ①.1 为什么值得单独一章

90% 的"agent 行为诡异"最后都追到消息上：多了一条历史、少了一个 tool_call_id、
工具结果塞进了 `content` 而不是 `ToolMessage`。这些都不是模型的问题，是消息造错了。
"""),

    ("md", """
## ② 环境与依赖

本章大部分结论**不需要调模型**（可以手造消息），只有 ⑤.3 需要一次真实调用。
"""),

    ("code", PREAMBLE + '''
nb.require_ready()
model = nb.make_model()
'''),

    ("md", """
## ③ 符号与变量

| 字段 | 属于 | 给谁看 | 说明 |
|---|---|---|---|
| `content` | 全部 | 模型 | 原始内容，str 或 provider 原始结构 |
| `content_blocks` | 全部 | 你 | 归一化后的标准块列表（v1 新增） |
| `.text` | 全部 | 你 | 纯文本拼接（**属性**，不是方法） |
| `tool_calls` | AIMessage | 框架 | 模型要求调用的工具，`[{name, args, id, type}]` |
| `invalid_tool_calls` | AIMessage | 你 | 解析失败的调用（坏 JSON / 缺参数） |
| `tool_call_id` | ToolMessage | 框架 | **必须**与某个 `tool_calls[i].id` 配对 |
| `usage_metadata` | AIMessage | 你 | token 账本（部分端点才回传） |
"""),

    ("md", """
## ④ 原理

### ④.1 一次工具往返的四条消息

```text
HumanMessage("旧金山天气怎么样")                    ← 你
AIMessage(tool_calls=[{name:"get_weather", id:"call_1", args:{"city":"..."}}])
ToolMessage(content="sunny", tool_call_id="call_1") ← 你的工具代码
AIMessage("旧金山今天晴")                          ← 模型看了工具结果后的总结
```

四条消息里，**只有第 2、3 条之间的 id 配对是框架强校验的**。配对断了，
下一次调模型时请求就是非法的——多数 provider 直接 400，LangGraph 会先抛自己的错。

### ④.2 `content` 三形态

| 形态 | 谁产生 | 例子 |
|---|---|---|
| `str` | 纯文本模型输出、你手写的输入 | `"你好"` |
| `list[dict]` | 多模态 / 带思考块的模型 | `[{"type":"text","text":"你好"}]` |
| `list[块对象]` | v1 的 provider 适配层 | `[TextBlock(...)]` |

`content_blocks` 把三者变成统一的标准块（`type` 字段区分 `text` / `tool_call` / `reasoning` / `image` …）。
**教学代码里永远用 `.text` 或 `content_blocks`，不要自己 if isinstance(content, str)**——那是自找麻烦。

### ④.3 官方锚点

<https://docs.langchain.com/oss/python/langchain/messages>（本章对应页；若 404 去 llms.txt 找新路径）。
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 手造四种消息（零 token）

先不看模型，把四种消息各造一条，`print` 出关键字段。注意 `AIMessage` 手写 `tool_calls` 时
`id` 是**你**负责的——模型生成时才由 provider 给。
"""),

    ("code", '''
human = HumanMessage("旧金山天气怎么样？")
system = SystemMessage("你是一个只回答天气的助手。")
ai_call = AIMessage(
    content="",
    tool_calls=[{"name": "get_weather", "args": {"city": "San Francisco"}, "id": "call_1", "type": "tool_call"}],
)
tool_result = ToolMessage(content="It's always sunny in San Francisco!", tool_call_id="call_1")

for msg in (system, human, ai_call, tool_result):
    print(f"{type(msg).__name__:<14} content={msg.content!r:<40} text={nb.text_of(msg)!r}")
    if getattr(msg, "tool_calls", None):
        print(f"{'':<14} tool_calls={msg.tool_calls}")
    if getattr(msg, "tool_call_id", None):
        print(f"{'':<14} tool_call_id={msg.tool_call_id}")
'''),

    ("md", """
### ⑤.2 坏 JSON 不会静默消失：`invalid_tool_calls`

模型偶尔会吐半截 JSON（`{"city": "San`）。框架不吞掉它，而是拆成两堆：
能解析的进 `tool_calls`，解析失败的进 `invalid_tool_calls`，并附上原始串和错误信息。

这里用 `additional_kwargs` 手工喂一个**坏调用**来复现（等价于模型吐坏 JSON）：
"""),

    ("code", '''
broken = AIMessage(
    content="",
    additional_kwargs={
        "tool_calls": [
            {"id": "call_bad", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "San'}},
        ]
    },
)

print("tool_calls        :", broken.tool_calls)
print("invalid_tool_calls:", broken.invalid_tool_calls)

nb.check(len(broken.tool_calls) == 0, "坏 JSON 没有进入 tool_calls")
nb.check(len(broken.invalid_tool_calls) == 1, "它进了 invalid_tool_calls（没有被静默丢弃）")
print("\\n原始串：", broken.invalid_tool_calls[0].get("args"))
print("错误  ：", broken.invalid_tool_calls[0].get("error"))
print("""
用法：生产代码里要显式检查 invalid_tool_calls 并把错误回灌给模型
（"你的参数不是合法 JSON，请重发"），否则这一轮会静默变成"模型没调工具"。
""")
'''),

    ("md", """
### ⑤.3 真实调用：三条消息与 token 账本

现在跑一次真的。观察：

- `content` 这次是什么形态？`content_blocks` 又是什么？
- `usage_metadata` 有没有值（不同端点差异很大）
- `response_metadata` 里 `finish_reason` 是什么

这一次调用**不带工具**，所以只有两条消息——顺便验证 ch01 的结论。
"""),

    ("code", '''
with nb.timer("一次普通对话"):
    reply = model.invoke([SystemMessage("用中文回答，最多 15 个字。"), HumanMessage("用一句话解释什么是 message。")])

print("类型        :", type(reply).__name__)
print("content     :", reply.content)
print("content 类型:", type(reply.content).__name__)
print("content_blocks:", reply.content_blocks)
print("text        :", reply.text)
print("usage_metadata:", getattr(reply, "usage_metadata", None))
print("finish_reason :", (reply.response_metadata or {}).get("finish_reason"))
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 配对规则：造一条"断链"的消息，看会发生什么

这是本章最值钱的实验。**先预测：** 报错 / 静默忽略 / 模型自己编一个结果？
"""),

    ("code", '''
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"It's always sunny in {city}!"


agent = create_agent(model=model, tools=[get_weather], system_prompt="用中文回答。")

# 手造一条"AI 要调工具，但没人给它结果"的历史：id 对不上
bad_history = [
    HumanMessage("旧金山天气怎么样？"),
    AIMessage(
        content="",
        tool_calls=[{"name": "get_weather", "args": {"city": "San Francisco"}, "id": "call_expected", "type": "tool_call"}],
    ),
    ToolMessage(content="It's always sunny in San Francisco!", tool_call_id="call_WRONG_ID"),
]

try:
    with nb.timer("故意制造 id 不配对"):
        out = agent.invoke({"messages": bad_history})
    print("居然没报错，返回：", nb.brief(out["messages"][-1], 120))
    print("→ 说明当前端点/版本对配对较宽容，但**不要依赖这种行为**，换 provider 就会 400。")
except Exception as exc:  # noqa: BLE001 - 这里就是要看错误长什么样
    print("✅ 如预期报错：", type(exc).__name__)
    print("   摘要：", str(exc).splitlines()[0][:220])
    print("""
这意味着：**工具结果必须由框架配对产生**。自己拼历史时，id 要从 AIMessage 里取，不要手写。
""")
'''),

    ("md", """
### ⑥.2 正确做法：让框架自己产生配对的 ToolMessage

对比一下"手工拼"和"跑一遍真循环"的差别——后者的 `tool_call_id` 一定是对的，
因为工具执行节点从 `AIMessage.tool_calls[i].id` 里读出来再塞进 `ToolMessage`。
"""),

    ("code", '''
with nb.timer("让框架自己配对"):
    good = agent.invoke({"messages": [HumanMessage("旧金山天气怎么样？")]})

msgs = good["messages"]
nb.show_messages(msgs)

ai_calls = [m for m in msgs if getattr(m, "tool_calls", None)]
tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
if ai_calls and tool_msgs:
    nb.check(
        tool_msgs[0].tool_call_id == ai_calls[0].tool_calls[0]["id"],
        "框架产生的 tool_call_id 与 tool_calls[0].id 严格相等",
    )
else:
    print("[WARN] 本次模型未调工具，配对规则无法演示；ch04 会用更强的工具描述再试。")
'''),

    ("md", """
### ⑥.3 认知修正（自己填）

```text
我原本以为：
实际上是：
证据（哪个 cell 的哪行输出）：
```

### ⑥.4 排错表

| 现象 | 原因 | 处理 |
|---|---|---|
| 模型"忘了"刚才说过的 | 历史没带上（自己拼的 `messages` 漏了） | 用 checkpointer（ch06）或带上完整历史 |
| `400 tool_call_id not found` | 自己拼历史时 id 写错 | 从 `AIMessage.tool_calls` 里取 id |
| 工具结果模型看不见 | 把结果塞进了 `HumanMessage` | 必须是 `ToolMessage(content=..., tool_call_id=...)` |
| `.text()` 报错 | v1 已改成属性 | 用 `msg.text`（不带括号） |
| `content` 是 list 导致拼接报错 | 多模态/思考块形态 | 用 `msg.text` 或 `content_blocks` |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：消息有四型、`content` 有三形；**`tool_calls[i].id` ↔ `ToolMessage.tool_call_id` 是唯一的强配对**，
配错就是非法请求。读内容一律走 `.text` / `content_blocks`。

**下一章**（ch03）转到模型层：`init_chat_model` 与直接构造的区别、`bind_tools` 到底往请求里加了什么、
以及为什么"同一个模型，`temperature` 会改变工具调用频率"。

**三问**：

1. 你的工具结果应该放在哪种消息里？（⑤.1 / ⑥.1）
2. 模型吐了半截 JSON，框架会静默丢弃吗？（⑤.2）
3. 为什么 `.content` 不能直接当字符串拼接？（④.2 / ⑥.4）
"""),
]
