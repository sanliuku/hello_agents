"""ch07 · 结构化输出：让模型返回可校验的数据。

对应教材：docs/langchain-family/langchain_learn/08-ch07-structured-output.md
写作取向：教怎么用（schema、策略选择、失败处理、端点差异），不拆源码。
"""

TITLE = "ch07 · 结构化输出"
OUT = "ch07-structured-output"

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

from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from pydantic import BaseModel, Field, ValidationError
'''

CELLS = [
    ("md", """
# ch07 · 结构化输出

## ① 本章你会得到什么

"让模型吐 JSON"是最常写在需求里、最容易出错的一件事。本章把它拆成三层，一层层做实：

| 层 | 你学到 | 证据 |
|---|---|---|
| schema | 用 pydantic 定义"什么算合格" | `model_json_schema()` 打出来 |
| 校验 | 不合格的数据**在进入业务代码前**被拦住 | `ValidationError` 的实际内容 |
| 策略 | `ToolStrategy` 与 `ProviderStrategy` 有何不同，本机为什么只能用前者 | 一个能跑通、一个报错 |

完成标志：别人再跟你说"让模型输出 JSON 就行"，你能反问三句：schema 谁定义？校验失败怎么办？端点支持吗？

## ①.1 先说结论

- v1 的入口是 `create_agent(..., response_format=Schema)`，结果在 `result["structured_response"]`
- 传 `dict` 形式的 JSON Schema **必须显式包一层策略**：`response_format=ToolStrategy(json_schema_dict)`
- 小模型（qwen3 这类）配 `ToolStrategy` 通常没问题；`ProviderStrategy`（走 `strict json_schema`）在本地端点常直接失败

## ①.2 官方锚点

<https://docs.langchain.com/oss/python/langchain/structured-output>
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
| $\\Sigma$ | schema（pydantic 模型 / TypedDict / JSON Schema dict） |
| $y$ | 模型原始输出（可能是文本，也可能是 `tool_calls`） |
| $\\hat{y}$ | 解析 + 校验后的对象，放在 `result["structured_response"]` |
| $\\text{valid}(y,\\Sigma)$ | 校验函数；失败抛 `ValidationError` |
| `ToolStrategy` | 把 $\\Sigma$ 伪装成一个工具，模型"调工具"来交付结构化数据 |
| `ProviderStrategy` | 用 provider 原生 `response_format=json_schema`（strict） |
"""),

    ("md", """
## ④ 原理

### ④.1 两种策略，本质区别只有一句

```text
ToolStrategy:      schema ──伪装成工具──▶ 模型输出 tool_calls ──解析──▶ ŷ
ProviderStrategy:  schema ──塞进请求体──▶ 模型输出 JSON 文本 ──解析──▶ ŷ
```

- 前者只需要端点支持 **tool calling**（Ollama 支持）
- 后者需要端点支持 **strict json_schema**（很多本地端点不支持）

所以在本地环境里，`ProviderStrategy` 不是"更好的选择"，而是"跑不起来的选择"——⑥.1 会验证。

### ④.2 校验失败怎么办：`handle_errors`

`ToolStrategy(handle_errors=True)`（默认）会把校验错误**回给模型**，让它重新生成一次。
这是"结构化输出"和"正则硬解析"的最大区别：**错误是模型能看见的反馈**，而不是你代码崩掉。

### ④.3 结果不在 `messages` 里

`result["messages"]` 仍是普通消息流；结构化结果单独放在 `result["structured_response"]`。
别去最后一条消息里 `json.loads`——那是老写法。
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 定义 schema 并手写校验（零 token）

先用**不花 token** 的方式把"什么算合格"钉死：pydantic 的校验和错误信息，就是你将来排错时要读的东西。
"""),

    ("code", '''
class Weather(BaseModel):
    """某个城市的天气摘要。"""

    city: str = Field(description="城市名")
    temperature_c: float = Field(description="摄氏温度")
    condition: Literal["sunny", "cloudy", "rain", "snow"] = Field(description="天气状况")


print("JSON Schema（模型看到的东西）：")
import json
print(json.dumps(Weather.model_json_schema(), ensure_ascii=False, indent=2)[:700])

print("\\n合格数据：", Weather(city="SF", temperature_c=22.5, condition="sunny"))

for bad, label in [
    ({"city": "SF", "temperature_c": "not-a-number", "condition": "sunny"}, "温度不是数字"),
    ({"city": "SF", "temperature_c": 22, "condition": "windy"}, "condition 不在枚举里"),
    ({"city": "SF", "condition": "sunny"}, "缺 temperature_c"),
]:
    try:
        Weather.model_validate(bad)
        print(f"{label} → 居然通过了？")
    except ValidationError as exc:
        first = exc.errors()[0]
        print(f"{label} → 被拦住：{first['loc']} {first['msg']}（{first['type']}）")
'''),

    ("md", """
### ⑤.2 让 agent 直接返回 `Weather` 对象

`response_format=` 收一个 pydantic 类，return 里就多一个 `structured_response` 键。
这次要 1 次模型请求（约 20 秒）。
"""),

    ("code", '''
agent = create_agent(
    model=model,
    tools=[],
    response_format=Weather,
    system_prompt="你是天气助手。只按 schema 交付数据。",
)

with nb.timer("结构化输出"):
    out = agent.invoke({"messages": [{"role": "user", "content": "旧金山今天晴，22.5 度。"}]})

print("返回的键：", list(out))
structured = out.get("structured_response")
print("structured_response：", structured, "| 类型：", type(structured).__name__)

if isinstance(structured, Weather):
    nb.check(True, "拿到的就是 Weather 实例（不是 dict、不是 JSON 字符串）")
    nb.check(structured.condition in {"sunny", "cloudy", "rain", "snow"}, "枚举字段被校验过")
else:
    print("[WARN] 没拿到 Weather 实例。看下面 messages 的最后一条，模型可能没按工具交付。")
    nb.show_messages(out["messages"])
'''),

    ("md", """
### ⑤.3 显式写上策略，并关掉自动重试

`response_format=Weather` 是简写，等价于 `ToolStrategy(Weather)`。显式写出来有三个好处：
能设 `tool_message_content`（工具消息里给模型的提示）、能控 `handle_errors`、代码可读。
"""),

    ("code", '''
agent_explicit = create_agent(
    model=model,
    tools=[],
    response_format=ToolStrategy(
        Weather,
        tool_message_content="已按 schema 收到数据。",
        handle_errors=True,   # 校验失败时把错误回给模型，让它重来一次
    ),
    system_prompt="你是天气助手。只按 schema 交付数据。",
)

with nb.timer("显式 ToolStrategy"):
    out2 = agent_explicit.invoke({"messages": [{"role": "user", "content": "东京多云，18 度。"}]})

print("structured_response：", out2.get("structured_response"))
nb.check(isinstance(out2.get("structured_response"), Weather), "显式策略同样拿到实例")
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 破坏实验：换 `ProviderStrategy`，看本机端点答不答应

**先预测：** 会失败吗？失败在哪一层——`create_agent` 装配时，还是 `invoke` 时？

`strict` 依赖 provider 的 `response_format={"type": "json_schema", "strict": true}`。
Ollama 的 OpenAI 兼容层大多不实现它，所以大概率在这里翻车。
"""),

    ("code", '''
agent_provider = create_agent(
    model=model,
    tools=[],
    response_format=ProviderStrategy(Weather, strict=True),
    system_prompt="你是天气助手。只按 schema 交付数据。",
)

try:
    with nb.timer("ProviderStrategy"):
        out3 = agent_provider.invoke({"messages": [{"role": "user", "content": "巴黎下雨，12 度。"}]})
    structured3 = out3.get("structured_response")
    print("居然成功了：", structured3)
    nb.check(isinstance(structured3, Weather), "本机端点支持 strict json_schema（少见）")
except Exception as exc:  # noqa: BLE001
    print("✅ 如预期失败：", type(exc).__name__)
    print("   摘要：", str(exc).splitlines()[0][:220])
    print("""
这条失败**是本章最有用的知识**：结构化输出的可行性取决于**端点能力**，不是取决于你会不会写代码。
选策略的顺序应该是：
  1. 端点支持 strict json_schema → ProviderStrategy（少一次工具往返，更快）
  2. 只支持 tool calling        → ToolStrategy（本机就是这种）
  3. 什么都不支持               → 自己写解析 + 校验（最后手段）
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
| `structured_response` 是 `None` | 模型没按工具交付 | 用 `ToolStrategy` 显式写；强化 system_prompt |
| 报 `json_schema` / `strict` 不支持 | 端点不实现 | 换 `ToolStrategy` |
| 传 dict schema 报错 | 没包策略 | `ToolStrategy(dict_schema)` |
| 每次都多一次模型调用 | 校验失败在重试 | 看 `handle_errors`；放宽 schema 或改描述 |
| 字段总缺一个 | schema 里该字段没有默认值、描述也不清 | 加 `Field(description=...)`，或给默认值 |
| 中文乱码/转义 | 端点返回的 JSON 被二次转义 | 用 pydantic 解析，别自己 `json.loads` |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：结构化输出 = schema（pydantic） + 策略（`ToolStrategy`/`ProviderStrategy`） +
校验反馈（`handle_errors`）；结果在 `result["structured_response"]`；
**能不能用 ProviderStrategy，取决于端点，不取决于你**。

**下一章**（ch08）进中间件：6 个钩子的执行顺序、`before_model` 与 `wrap_model_call` 的区别、
以及三个能立刻用上的内置中间件（重试、调用上限、摘要压缩）。

**三问**：

1. `ToolStrategy` 与 `ProviderStrategy` 的本质差别是什么？（④.1）
2. 校验失败时，谁看到了错误？（④.2）
3. 为什么本地端点常常只能用前者？（⑥.1）
"""),
]
