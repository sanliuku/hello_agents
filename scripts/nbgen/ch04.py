"""ch04 · Tool 层：怎么写工具、怎么让它被调用、出错了怎么办。

对应教材：docs/langchain-family/langchain_learn/05-ch04-tool-layer.md
写作取向：教怎么用（写法、schema、校验、错误、选择），不拆源码。
"""

TITLE = "ch04 · Tool 层"
OUT = "ch04-tools"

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
from langchain.agents.middleware import ToolErrorMiddleware
from langchain.tools import tool
from pydantic import BaseModel, Field
'''

CELLS = [
    ("md", """
# ch04 · Tool 层

## ① 本章你会得到什么

工具是 agent 的"手脚"，也是**最好调、最容易调坏**的一层。本章四件事：

1. **写法**：`@tool` 三种常见形态（裸装饰 / 带 `args_schema` / `StructuredTool`），各自什么时候用
2. **校验**：参数不合 schema 时，框架在**执行前**就拦住（不是让模型胡来）
3. **错误**：工具抛异常，默认会炸掉整轮；`ToolErrorMiddleware` 才让它变成"模型能看到的一条错误消息"
4. **被调用**：为什么同一个工具，改个名字调用率就变了

完成标志：你能看着一个工具函数说出"模型会看到什么 description、什么参数、失败会怎样"。

## ①.1 一条铁律

**工具返回值用 `str`。** 模型只读文本；返回 dict 会被 `str()` 掉，返回自定义对象更是灾难。
结构化数据想保留？用 `response_format="content_and_artifact"`（⑤.5）。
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
| $f$ | 你的普通 Python 函数 |
| $\\text{tool}(f)$ | 包成 `BaseTool` 后的对象（可 `.invoke({"k": v})`） |
| $S$ | pydantic 模型：参数校验器 + schema 来源 |
| $\\text{desc}$ | 模型看到的描述（docstring 原文） |
| $E$ | 工具抛出的异常 |
"""),

    ("md", """
## ④ 原理

### ④.1 工具执行的 4 步

```text
模型给出 tool_calls[i] = {name, args, id}
   ↓ ① 找工具（name → 注册表）
   ↓ ② 校验 args（pydantic，失败即拒绝，不进函数体）
   ↓ ③ 调用函数
   ↓ ④ 把返回值包成 ToolMessage(content=..., tool_call_id=id)
```

**②是关键**：校验发生在你的函数体之前。所以"模型传了缺参数"不会让你的代码收到半个参数。

### ④.2 三种写法怎么选

| 写法 | 何时用 | 代价 |
|---|---|---|
| `@tool` 装饰普通函数 | 90% 的情况 | 参数类型只能靠注解 + docstring |
| `@tool(args_schema=Model)` | 参数多、要枚举/范围/示例 | 多写一个类，但 schema 完全可控 |
| `StructuredTool.from_function(func, args_schema=...)` | 不想用装饰器（动态注册） | 等价，写法更显式 |

### ④.3 错误处理：默认是"炸"，不是"吞"

工具抛异常 → 整轮 `invoke` 抛异常。这在开发时很好（错误可见），在生产时很糟（一次超时炸掉整个会话）。
`ToolErrorMiddleware` 把异常转成一条 `ToolMessage`（内容是错误信息），模型看到后可以**自己改方案**——
这是 agent 与"函数调用"的关键差别。注意它是**显式白名单**：必须传 `on_error` 回调，
你在回调里返回文本的异常才会被转成消息，返回 `None` 的照旧往上抛。

### ④.4 官方锚点

<https://docs.langchain.com/oss/python/langchain/tools>
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 三种写法，同一个工具

下面用同一个"查天气"分别写成三种形态，对比它们的 schema 差异（零 token）。
"""),

    ("code", '''
# ① 裸装饰：最常用
@tool
def weather_v1(city: str) -> str:
    """查询城市天气。"""
    return f"{city}: sunny, 22C"


# ② 带 pydantic schema：参数有枚举/范围/说明时用
class WeatherArgs(BaseModel):
    city: str = Field(description="城市名，例如 San Francisco")
    unit: str = Field(default="celsius", description="温度单位：celsius 或 fahrenheit")


@tool(args_schema=WeatherArgs)
def weather_v2(city: str, unit: str = "celsius") -> str:
    """查询城市天气（带单位）。"""
    return f"{city}: sunny, 22 {unit}"


# ③ 不用装饰器：动态注册时用
from langchain_core.tools import StructuredTool

weather_v3 = StructuredTool.from_function(
    func=lambda city: f"{city}: sunny, 22C",
    name="weather_v3",
    description="查询城市天气（StructuredTool 版）。",
)

for t in (weather_v1, weather_v2, weather_v3):
    print(f"{t.name:<12} args_schema={t.args_schema.__name__ if hasattr(t.args_schema, '__name__') else t.args_schema}")
    print(f"{'':<12} description={t.description!r}")
    print(f"{'':<12} args keys={list(t.args.keys()) if isinstance(t.args, dict) else t.args}")
    print()
'''),

    ("md", """
### ⑤.2 校验发生在函数体之前

直接调用工具（不经模型），故意给错的参数。注意错误类型和"函数体有没有被执行"。
"""),

    ("code", '''
print("正常调用：", weather_v2.invoke({"city": "San Francisco"}))
print("用默认值：", weather_v2.invoke({"city": "Tokyo", "unit": "fahrenheit"}))

for bad_payload, label in [
    ({}, "缺 city"),
    ({"city": "SF", "unit": "kelvin"}, "unit 不是枚举内的值（本次是自由字符串，不会拦）"),
]:
    try:
        print(f"{label} → ", weather_v2.invoke(bad_payload))
    except Exception as exc:  # noqa: BLE001
        print(f"{label} → 被拦住：{type(exc).__name__}: {str(exc).splitlines()[0][:120]}")

print("""
重点：缺必填参数时，**你的函数体一行都没跑**（否则会看到 NameError 或别的）——校验在前。
""")
'''),

    ("md", """
### ⑤.3 工具抛异常：默认行为

写一个一定失败的工具，先看**裸调用**是什么样。这是 ⑥.1 对照组的基准。
"""),

    ("code", '''
@tool
def get_stock_price(symbol: str) -> str:
    """查询股票价格。symbol 例如 AAPL。"""
    raise RuntimeError(f"行情服务不可用（symbol={symbol}）")


try:
    get_stock_price.invoke({"symbol": "AAPL"})
except Exception as exc:  # noqa: BLE001
    print("裸调用 → 异常直接冒出来：", type(exc).__name__, "|", str(exc)[:100])
'''),

    ("md", """
### ⑤.4 放进 agent：不加中间件会怎样

模型要求调这个工具时，异常会一路冒到你的 `invoke` 调用处。**先预测：** 会不会返回部分结果？
"""),

    ("code", '''
agent_bare = create_agent(
    model=model,
    tools=[get_stock_price],
    system_prompt="你是助手。需要行情时必须调用工具。用中文回答。",
)

try:
    with nb.timer("工具抛异常 · 无中间件"):
        out = agent_bare.invoke({"messages": [{"role": "user", "content": "AAPL 现在多少钱？"}]})
    print("居然没炸，最后一条：", nb.brief(out["messages"][-1], 100))
    print("[WARN] 说明模型这次没调工具，或端点吞了异常——看输出里的节点轨迹再判断。")
except Exception as exc:  # noqa: BLE001
    print("✅ 如预期炸了：", type(exc).__name__)
    print("   摘要：", str(exc).splitlines()[0][:180])
    print("""
这就是**生产事故的雏形**：一个下游服务抖动，整个会话 500。
""")
'''),

    ("md", """
### ⑤.5 挂上 `ToolErrorMiddleware`：错误变成模型能读的消息

同一个工具、同一个问题，只多挂一个中间件。注意最终答复的语气——模型**知道**工具失败了。
"""),

    ("code", '''
def report_tool_error(exc: Exception, request) -> str:
    """把异常翻译成一句人话交给模型。返回 None 则让异常继续往上抛。"""
    name = (getattr(request, "tool_call", None) or {}).get("name", "工具")
    return f"{name} 执行失败：{type(exc).__name__}: {exc}。请如实告知用户，不要编造结果。"


agent_safe = create_agent(
    model=model,
    tools=[get_stock_price],
    system_prompt="你是助手。需要行情时必须调用工具；工具失败就如实告知用户。用中文回答。",
    # 注意：on_error 是必填的，而且它同时是一道白名单——
    # 只有你返回了内容的那类异常才会变成 ToolMessage，其余异常照旧往上抛。
    middleware=[ToolErrorMiddleware(on_error=report_tool_error)],
)

with nb.timer("工具抛异常 · 有 ToolErrorMiddleware"):
    out = agent_safe.invoke({"messages": [{"role": "user", "content": "AAPL 现在多少钱？"}]})

nb.show_messages(out["messages"])

err_msgs = [
    m for m in out["messages"]
    if type(m).__name__ == "ToolMessage" and ("失败" in nb.text_of(m) or "不可用" in nb.text_of(m))
]
if err_msgs:
    nb.check(True, "工具异常被转成了 ToolMessage，模型拿到了错误文本")
else:
    print("[WARN] 没看到错误 ToolMessage：可能模型这次没调工具。多跑一次或把 system_prompt 说得更硬。")
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 破坏实验：改个工具名，调用率就变了

**先预测：** 把 `get_weather` 改成 `do_it`，模型还会调它吗？

这不是玄学：工具名是 description 的一部分，泛化的名字会让模型犹豫（尤其小模型）。
"""),

    ("code", '''
@tool("do_it")
def vague(city: str) -> str:
    """做一些事情。"""
    return f"{city}: ok"


agent_vague = create_agent(model=model, tools=[vague], system_prompt="用中文回答。")

with nb.timer("名字含糊的工具"):
    result = agent_vague.invoke({"messages": [{"role": "user", "content": "旧金山天气怎么样？"}]})

called = any(type(m).__name__ == "ToolMessage" for m in result["messages"])
print("是否调用了工具：", called)
print("最终回答：", nb.brief(result["messages"][-1], 120))
print("""
结论：**工具名 + docstring 是提示词的一部分**。名字要动词化且具体（`get_weather`），
描述要写"什么时候用"而不只是"是什么"。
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
| 模型不调工具 | 名字/描述太泛 | 改 `name` 与 docstring，见 ⑥.1 |
| 模型传错参数类型 | 注解缺失或太宽（全 `str`） | 用 `args_schema` 收紧（⑤.1 ②） |
| agent 整轮崩 | 工具抛异常且无中间件 | 挂 `ToolErrorMiddleware`（⑤.5） |
| 工具结果模型看不懂 | 返回了 dict / 对象 | 返回 `str` |
| 工具被调两次 | 描述里没写"结果已足够" | 描述末尾加"拿到结果后直接回答，不要重复调用" |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：工具 = 函数 + schema（来自名字/注解/docstring）+ 校验 + 错误策略；
**校验在函数体之前**，**错误默认会炸**，`ToolErrorMiddleware` 才是生产配置。

**下一章**（ch05）进状态层：`messages` 为什么能"追加"而不是"覆盖"，`add_messages` 到底做了什么，
以及自己定义 state 时 reducer 写错的两种典型症状。

**三问**：

1. 参数缺一个必填项时，你的函数体会被执行吗？为什么？（⑤.2）
2. 不加 `ToolErrorMiddleware`，工具里的 `raise` 会走到哪里？（⑤.4）
3. 同一个函数，改名字为什么影响调用率？（⑥.1）
"""),
]
