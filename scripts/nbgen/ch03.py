"""ch03 · Model 层：怎么选、怎么配、怎么把工具塞进请求。

对应教材：docs/langchain-family/langchain_learn/04-ch03-model-layer.md
写作取向：教怎么用（选型、参数、绑工具、看请求），不拆源码。
"""

TITLE = "ch03 · Model 层"
OUT = "ch03-models"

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
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
'''

CELLS = [
    ("md", """
# ch03 · Model 层

## ① 本章你会得到什么

模型层只有三件事，本章把三件都做实：

1. **怎么选**：`init_chat_model` vs 直接 `ChatOpenAI`，什么时候用哪个
2. **怎么配**：`temperature` / `max_tokens` / `timeout` / `max_retries` 各自影响什么，以及本机 Ollama 的坑
3. **怎么绑工具**：`bind_tools` 到底往请求里加了什么（把 schema 打出来看），以及它怎么改变返回值

完成标志：你能自己回答"为什么我这个 agent 老是不调工具"——因为你能看到模型收到的工具描述。

## ①.1 本机约束

Ollama 的 OpenAI 兼容层只实现了 OpenAI 协议的一个子集，本章会点明哪些参数**在这儿无效**：

| 参数 | 本机是否生效 | 备注 |
|---|---|---|
| `temperature` | ✅ | 传给 `options.temperature` |
| `max_tokens` | ✅ | 映射成 `num_predict` |
| `timeout` / `max_retries` | ✅ | 客户端侧行为，与本机无关 |
| `reasoning_effort` | ❌ | 官方不支持 ChatOllama 系 |
| `strict`（结构化输出） | ❌ | 需要 provider 支持 |
| `parallel_tool_calls` | ⚠️ | 端点可能忽略 |
"""),

    ("md", """
## ② 环境与依赖

本章需要一个可用的端点（`require_ready()` 会探活）。
"""),

    ("code", PREAMBLE + '''
nb.require_ready()
model = nb.make_model()
print("当前模型对象：", type(model).__name__)
print("model 名      ：", getattr(model, "model_name", None) or getattr(model, "model", None))
'''),

    ("md", """
## ③ 符号与变量

| 符号 | 含义 |
|---|---|
| $M$ | 一个 `BaseChatModel` 实例（一个**无状态**的请求构造器） |
| $\\theta$ | 构造参数（temperature/max_tokens/timeout/…） |
| $T$ | 工具 schema 列表（`bind_tools` 的输入） |
| $B=M.\\text{bind\\_tools}(T)$ | 绑定后的 Runnable，`B.kwargs` 里能看到塞进请求的东西 |
| $y=M(x)\\in\\{$AIMessage, AIMessageChunk$\\}$ | 一次调用的返回 |
"""),

    ("md", """
## ④ 原理

### ④.1 两条入口，一条通路

```text
init_chat_model("qwen3:latest", model_provider="openai", base_url=...)  ─┐
ChatOpenAI(model="qwen3:latest", base_url=...)                          ─┴→ BaseChatModel → .invoke()
```

两者最终都是同一个 `ChatOpenAI`。**选型建议**：

- 教学/固定环境 → 直接 `ChatOpenAI(...)`，参数一目了然，报错位置清楚
- 产品代码/多 provider 切换 → `init_chat_model(...)`，把 provider 差异挡在一层后面

⚠️ 官方文档里的 `init_chat_model("provider:model")` 短串形式**对自建端点无效**，必须显式给
`model=` + `model_provider=` + `base_url=`（这是 b2 调研里第一条踩坑记录）。

### ④.2 模型对象是无状态的

`ChatOpenAI` 不保存对话历史。所谓"多轮"，是每次调用**重新把整个 `messages` 列表发过去**。
这解释了两件事：为什么历史越长越慢越贵；为什么 ch06 的 checkpointer 是必需品而不是优化项。

### ④.3 `bind_tools` 只做一件事：往请求里加字段

它不执行工具、不改返回值类型，只是把 `tools=[{...json schema...}]` 塞进后续每次请求的 payload。
模型看到 schema 后**自己决定**是否输出 `tool_calls`。所以"模型不调工具"99% 是 schema 的问题，不是代码的问题。

### ④.4 官方锚点

<https://docs.langchain.com/oss/python/langchain/models>
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 从 docstring 到 JSON Schema（零 token，最关键的一节）

模型的"工具知识"完全来自这段 schema。`convert_to_openai_tool` 是公开工具函数，能直接看到
你的函数被翻译成了什么——**调不出工具时先看它**。
"""),

    ("code", '''
@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """查询指定城市的当前天气。

    Args:
        city: 城市名，例如 "San Francisco"。
        unit: 温度单位，"celsius" 或 "fahrenheit"。
    """
    return f"{city}: 22 degrees {unit}"


import json

schema = convert_to_openai_tool(get_weather)
print(json.dumps(schema, ensure_ascii=False, indent=2))
'''),

    ("md", """
**观察三件事**（这三条决定了模型能不能正确调用）：

1. `function.description` = 你的 docstring **全文**（含 Args 段）→ 写得含糊，模型就猜
2. `function.parameters.properties` = 参数名 + 类型 + 描述
3. **没有** `required: []` 之外的东西——`unit` 有默认值所以不在 required 里

> 实用结论：**docstring 就是提示词**。它比 `system_prompt` 更直接影响工具调用，因为你没法在
> system_prompt 里逐条解释每个工具什么时候该用。

### ⑤.2 `bind_tools` 把 schema 塞进了哪里

`bind_tools` 返回的是 `RunnableBinding`，它的 `.kwargs` 就是"每次请求都会带上的额外字段"。
"""),

    ("code", '''
bound = model.bind_tools([get_weather])

print("绑定后对象类型：", type(bound).__name__)
print("kwargs 的键    ：", list(bound.kwargs))
tool_payload = bound.kwargs["tools"]
print("tools 是列表   ：", isinstance(tool_payload, list), "长度", len(tool_payload))
print("工具名         ：", tool_payload[0]["function"]["name"])
print("\\n对比：未绑定的 model 有 kwargs 吗？", list(getattr(model, "kwargs", {}) or {}))
'''),

    ("md", """
### ⑤.3 绑了工具，返回值就变了

同一个问题，`model` 直接答；`bound` 则可能回 `tool_calls` 而不是文字。这就是 agent 循环的起点。
"""),

    ("code", '''
question = "What's the weather in San Francisco? Use the tool."

with nb.timer("未带工具"):
    plain = model.invoke(question)
print("未带工具 → content:", nb.brief(plain, 80), "| tool_calls:", plain.tool_calls)

with nb.timer("带工具"):
    with_tools = bound.invoke(question)
print("带工具   → content:", nb.brief(with_tools, 80))
print("           tool_calls:", with_tools.tool_calls)

if with_tools.tool_calls:
    nb.check(True, "带工具时模型输出了 tool_calls（agent 循环得以启动）")
else:
    print("[WARN] 这次模型没调工具。回看 ⑤.1 的 schema：docstring 够不够明确？反复不调就改描述。")
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 参数真的生效吗：`max_tokens` 截断实验

`max_tokens` 太小 → 模型被硬截断，`finish_reason` 应该是 `"length"`。这是一个**可断言的证据**，
比"看起来变短了"可靠。
"""),

    ("code", '''
short = nb.make_model(max_tokens=8)
with nb.timer("max_tokens=8"):
    cut = short.invoke("用一段话解释什么是 LangGraph，越多越好。")

print("content      :", repr(nb.text_of(cut)))
print("finish_reason:", (cut.response_metadata or {}).get("finish_reason"))
print("output_tokens:", (getattr(cut, "usage_metadata", None) or {}).get("output_tokens"))

reason = (cut.response_metadata or {}).get("finish_reason")
if reason == "length":
    nb.check(True, "max_tokens 生效：被截断且 finish_reason=length")
else:
    print(f"[WARN] finish_reason={reason!r}（不同端点命名不一，重点看 content 是否被砍断）")
'''),

    ("md", """
### ⑥.2 破坏实验：把 `base_url` 改错一个字符

**先预测：** 报什么错？在哪一步报？会不会重试很久？

这一步故意用错端点，并加上 `max_retries=0` 让失败快点暴露（默认会重试 2 次，看着像"卡住"）。
"""),

    ("code", '''
from langchain_openai import ChatOpenAI

broken = ChatOpenAI(
    model=nb.model_name(),
    base_url="http://localhost:11434/v1-wrong",   # 故意的
    api_key="not-needed",
    timeout=10,
    max_retries=0,
)

try:
    broken.invoke("hi")
    print("居然成功了？说明这个端点容忍了错误路径，检查 base_url 实际值。")
except Exception as exc:  # noqa: BLE001
    print("✅ 失败信息：", type(exc).__name__)
    print("   摘要：", str(exc).splitlines()[0][:200])
    print("""
排错口诀：**先看 base_url（必须带 /v1），再看 model 名，最后看 api_key**。
`max_retries=0` 是排错时的好习惯——默认 2 次重试会把"立刻就错"变成"卡 30 秒"。
""")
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
| `Connection refused` | Ollama 没起 | `ollama serve`（CPU 模式见 ch00） |
| `404 Not Found` | `base_url` 少了 `/v1` | 补上 |
| `model not found` | tag 写错 | `ollama list` 核对 |
| 首次调用 90 秒 | 模型在换入内存 | 之后 10–20s，属正常 |
| 模型从不调工具 | docstring 太含糊 / 工具名太泛 | 改描述，用 ⑤.1 的 schema 复查 |
| 一直在重试 | `max_retries` 默认 2 | 排错期设 0 |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：模型对象是**无状态的请求构造器**；`bind_tools` 只是把 schema 塞进请求；
模型调不调工具，取决于你 ⑤.1 看到的那段 description。

**下一章**（ch04）专门讲 Tool 层：`@tool` 的四种写法、参数校验失败时会发生什么、
工具抛异常该吞还是该抛——以及为什么"工具返回字符串"是最稳的选择。

**三问**：

1. `init_chat_model("openai:qwen3")` 在本机为什么不行？（④.1）
2. `max_tokens=8` 时你怎么**证明**参数生效了，而不是模型自己想短答？（⑥.1）
3. 同一个模型，`bind_tools` 前后返回值差在哪？（⑤.3）
"""),
]
