"""ch00 · 环境与地图：从一条命令到第一个能跑的 agent。

对应教材：docs/langchain-family/langchain_learn/01-ch00-environment-and-map.md
写作取向：**教怎么用**（官方文档为准），不拆源码。
"""

TITLE = "ch00 · 环境与地图"
OUT = "ch00-setup-and-map"

PREAMBLE = '''
import sys
from pathlib import Path

# 向上找 notebooks/_nb_common.py —— 从仓库根或 notebooks/langchain 打开都能跑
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
'''

CELLS = [
    ("md", """
# ch00 · 环境与地图

> 这是 LangChain v1 教程系列的第 0 章。**读完跑完这一章，你要能回答一个问题：一次 `agent.invoke()` 到底发生了几个来回？**

## ① 本章你会得到什么

一句话：**在你自己的机器上，用四条消息看清一次完整的"模型→工具→模型"闭环**，并拿到本机环境指纹（后面每一章的结论都挂在它上面）。

完成标志（本章末尾会自动校验）：

- 屏幕上出现 `[1] AIMessage` 带 `tool_calls`，`[2] ToolMessage` 带 `tool_call_id`
- 你知道 `@tool` 的 docstring 去哪了（提示：它进了模型的提示词）
- 你的环境指纹里 `endpoint_reachable : True`

## ①.1 适用与不适用

| 适用 | 不适用 |
|---|---|
| 想用 LangChain v1 写第一个 agent 的人 | 想读框架源码的人（那是另一套材料） |
| 已有 OpenAI 兼容端点（本机 Ollama 或任何云厂商） | 需要 GPU 加速、需要 LangGraph 深水区 |

## ①.2 学习契约（四条，先同意再做）

1. **先预测，再运行**：每段代码跑之前，先在心里写下预期输出。不符就是认知缺口，值得记一笔。
2. **每章至少做一次破坏实验**：故意改坏，看报错。不做等于没学。
3. **每章写一条认知修正**：固定格式 `我原本以为…实际上…`。本章末尾留了位置。
4. **不复制粘贴**：手敲一遍，敲错、报错、修好——这才是学习本身。
"""),

    ("md", """
## ② 环境与依赖

### ②.1 依赖清单（本机实测版本）

| 包 | 版本 | 作用 |
|---|---|---|
| `langchain` | 1.4.6 | v1 门面：`create_agent`、middleware、messages |
| `langchain-core` | 1.6.12 | 消息、工具、模型的基类 |
| `langgraph` | 1.2.16 | 图运行时（`create_agent` 返回的就是它） |
| `langchain-openai` | 1.7.2 | OpenAI 兼容端点客户端（本机指向 Ollama） |
| `python-dotenv` | 1.2.4 | 读 `.env` |

装依赖（仓库根目录，已装可跳过）：

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -U langchain langchain-openai langgraph python-dotenv
.\\\\.venv\\\\Scripts\\\\python.exe -m pip install nbformat nbclient ipykernel   # 只为执行 notebook
```

### ②.2 模型端点：本机 Ollama，且**强制 CPU**

`.env` 里三行决定了后面所有输出：

```env
LLM_API_KEY=ollama
LLM_MODEL_ID=qwen3:latest
LLM_BASE_URL=http://localhost:11434/v1
LLM_TIMEOUT=120
```

启动服务（**CPU 模式**，把 GPU 留给别的活）：

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; $env:GGML_VK_VISIBLE_DEVICES="-1"; $env:OLLAMA_VULKAN="false"
ollama serve
```

> 为什么显式关 GPU：Ollama 默认会抢占显存；`CUDA_VISIBLE_DEVICES=-1` 让它看不到 GPU，
> `OLLAMA_VULKAN=false` 关掉 Vulkan 后端。显存一旦被吃满，别的程序就抢不回来了。

### ②.3 代价先讲清

CPU 推理的实测代价（qwen3:latest，本机）：**冷启动首次约 90 秒**，热身后**单次 10–20 秒**。
所以本教程每章只安排 2–5 次真正的模型调用，其余都是本地可验证的结构性观察。
"""),

    ("md", """
## ③ 符号与变量

本章代码里出现的名字，与后文公式/图示一一对应：

| 符号 | 代码里的名字 | 含义 |
|---|---|---|
| $m$ | `model` | 聊天模型实例（这里是本地 qwen3） |
| $T$ | `tools` | 工具列表，每个工具会被转成 JSON Schema 交给模型 |
| $s$ | `system_prompt` | 系统提示词，决定 agent 的人设与边界 |
| $h$ | `messages` | 消息历史，agent 的**唯一**状态字段 |
| $\\tau$ | `tool_calls` | 模型请求调用工具的结构化意图 |
| — | `content_blocks` | v1 归一化后的内容块（文本/工具调用/图片…） |
"""),

    ("md", """
## ④ 原理：`agent = model + tools + system_prompt + middleware`

LangChain v1 只有**一个** agent 入口：`create_agent`。它把一个"模型 ↔ 工具"的循环编成一张图，
图里固定这么几个节点：

```text
        ┌─────────┐   tool_calls 非空   ┌────────┐
input → │  model  │ ─────────────────→ │ tools  │ → 回到 model
        └─────────┘                    └────────┘
             │ tool_calls 为空
             ▼
           output
```

三个关键事实（后面各章会逐个放大）：

1. **状态只有 `messages`**，而且是 append-only。加字段要显式声明的 `state_schema`（ch05）。
2. **图跑完不等于答完**：`invoke` 返回的是**整条轨迹**，不是最后一句话（本章就要看到这一点）。
3. **记忆不在这张图里**：要跨轮对话，得挂 `checkpointer` + `thread_id`（ch06）。

官方对应页：<https://docs.langchain.com/oss/python/langchain/agents>（页面路径若 404，
去 <https://docs.langchain.com/llms.txt> 找新位置——官网路径改过好几次）。
"""),

    ("md", """
## ⑤ 实现

### ⑤.1 引入公共 preamble

整个教程系列只有一份 preamble（`notebooks/_nb_common.py`），notebook 只 import 不复制。
这样换模型、换端点、改超时，只需要改一处。
"""),

    ("code", PREAMBLE),

    ("md", """
### ⑤.2 先看环境指纹（降级可见）

**先验环境再写代码**是这条工作流的第一条纪律：环境不对，后面所有"跑通了"都是假的。
`show_fingerprint()` 会把不可用的项直接标 ❌，而不是让你在第 10 个 cell 才发现。
"""),

    ("code", '''
fingerprint = nb.show_fingerprint()
nb.check(fingerprint["langchain"] != "MISSING", f"langchain 已安装（{fingerprint['langchain']}）")
nb.check(fingerprint["endpoint_reachable"], f"模型端点可达：{fingerprint['base_url']}")
print("\\n本机模型：", fingerprint["model"])
'''),

    ("md", """
### ⑤.3 写第一个工具：docstring 就是提示词

`@tool` 装饰器干三件事：把函数名变成工具名、把类型注解变成参数 Schema、把 docstring 变成**给模型看的说明**。
第三件最容易被忽略——**模型只能看见 docstring，看不见你的函数体**。
"""),

    ("code", '''
from langchain.tools import tool


@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。当用户询问某地天气时必须调用此工具。

    Args:
        city: 城市名，例如 "San Francisco"
    """
    return f"It's always sunny in {city}!"


# 工具的"给模型看"的那一半，长这样：
print("name       :", get_weather.name)
print("description:", get_weather.description)
print("args schema:", get_weather.args)
'''),

    ("md", """
### ⑤.4 组装 agent，先看它的结构（零 token）

`create_agent(...)` 只是**装配**，不发请求。所以这一步不花钱、不花时间——
但能看到图里到底有几个节点，这是理解后面 middleware 的坐标系。
"""),

    ("code", '''
from langchain.agents import create_agent

model = nb.make_model()
agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant. 用中文回答，简洁。",
)

graph = agent.get_graph()
print("节点：", list(graph.nodes))
print("\\nMermaid 图（粘到支持 Mermaid 的编辑器里就能画出来）：")
print(graph.draw_mermaid())
'''),

    ("md", """
### ⑤.5 真正跑一次：看清四条消息

这一段是本章的核心。注意三件事：

- `nb.timer` 会把真实耗时打出来（CPU 推理，十几秒是正常的）
- `invoke` 的入参永远是 `{"messages": [...]}`
- 返回的是**整条轨迹**，`result["messages"]` 有 4 条
"""),

    ("code", '''
question = "What's the weather in San Francisco?"

with nb.timer("一次完整 invoke（含工具调用）"):
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})

nb.hr("完整消息轨迹")
nb.show_messages(result["messages"])
'''),

    ("md", """
## ⑥ 验证与示例

### ⑥.1 四条消息的断言

不看输出也能预测结构——这就是"会了"和"跑通了"的区别。下面每条都是可判定的：
"""),

    ("code", '''
messages = result["messages"]
types = [type(m).__name__ for m in messages]
print("消息类型序列：", types)

nb.check(types[0] == "HumanMessage", "第 0 条是 HumanMessage（用户输入）")
nb.check(types[-1] == "AIMessage", "最后一条是 AIMessage（最终回答）")

ai_with_calls = [m for m in messages if getattr(m, "tool_calls", None)]
tool_msgs = [m for m in messages if type(m).__name__ == "ToolMessage"]

if ai_with_calls and tool_msgs:
    call = ai_with_calls[0].tool_calls[0]
    nb.check(True, f"模型请求调用工具：{call['name']}({call['args']})")
    nb.check(
        tool_msgs[0].tool_call_id == call["id"],
        "ToolMessage.tool_call_id 与 AIMessage.tool_calls[0].id 配对（这条链断了图就报错）",
    )
    nb.check("sunny" in nb.text_of(tool_msgs[0]).lower(), "工具返回值确实回到了消息轨迹里")
else:
    print("[WARN] 模型这次没有调用工具，走的是退化路径（直接回答）。")
    print("       这不是代码错，是模型行为差异；ch04 会专门讨论工具描述怎么写才稳。")
'''),

    ("md", """
### ⑥.2 破坏实验：把 docstring 删掉会怎样

**先预测再看结果。** 预测写在下面这行注释里，跑完对照：

> 我的预测：__________（会 / 不会 调用工具，因为 …）

预期：模型不再调用工具（因为它不知道这个函数是干嘛的），直接编一个答案。
如果你实测发现它**仍然调用**了，那说明该模型对函数名也有足够的语义联想——
两种结果都值得记下来，**结论是"docstring 是提示词的一部分"，而不是"删了必然失效"**。
"""),

    ("code", """
from langchain.tools import tool as tool_decorator

EXPLAIN = (
    "description 不是「可选优化项」；"
    "description = docstring（或显式传入）→ 模型看到的工具说明 → 决定它调不调、怎么填参数；"
    "所以写工具时，docstring 要写「什么时候该用它」，而不是「它是什么」。"
)

try:
    @tool_decorator
    def get_weather_no_doc(city: str) -> str:
        return f"It's always sunny in {city}!"
except ValueError as exc:
    print("✅ 如预期，连工具都没建成：", exc)
    print(EXPLAIN)

# 显式传 description 能绕过接口约束，但描述质量才决定调用率 —— 对比下面两条。
# 注意：@tool 的第一个位置参数是 **名字**，描述要用 description= 关键字传，别传错位。
@tool_decorator("lookup_weather", description="查天气")
def vague(city: str) -> str:
    \"\"\"查询。\"\"\"
    return "sunny"


@tool_decorator(
    "get_weather",
    description="获取指定城市的当前天气，返回温度与天气状况；当用户询问某地天气时必须使用",
)
def precise(city: str) -> str:
    \"\"\"获取指定城市的当前天气。参数 city 用英文城市名，例如 Tokyo。\"\"\"
    return "sunny, 22C"


print("含糊描述 :", repr(vague.description))
print("清楚描述 :", repr(precise.description))
nb.check(
    "必须使用" in precise.description and len(precise.description) > len(vague.description),
    "工具描述可以被工程化：写清触发条件，比写清功能更重要",
)
"""),

    ("md", """
### ⑥.3 认知修正（自己填）

固定格式，一条就够，但必须是你**真的被推翻**的那条：

```text
我原本以为：
实际上是：
证据（哪个 cell 的哪行输出）：
```

### ⑥.4 排错表

| 现象 | 原因 | 处理 |
|---|---|---|
| `Connection error` | Ollama 没启动 | `ollama serve`（CPU 模式见 ②.2） |
| `model not found` / 404 | `LLM_MODEL_ID` 与 `ollama list` 里的 tag 不一致 | 改 `.env`，注意 `:latest` 后缀 |
| 一直不返回 | 首次加载模型（约 90 秒） | 等；或先 `ollama run qwen3` 预热 |
| `tool_calls` 一直为空 | 该模型/端点不支持 function calling | 换支持工具调用的模型；**这是环境问题，别改代码** |
| 中文乱码 | 控制台编码 | notebook 一般不受影响；脚本用 `chcp 65001` |
"""),

    ("md", """
## ⑦ 结论与下一步

**本章的一句话结论**：`create_agent` 编出来的是一张"model ↔ tools"的图；一次 `invoke` 的产物是
**整条消息轨迹**（用户 → 带 tool_calls 的 AI → ToolMessage → 最终 AI），而不是一句话。

**下一章**（ch01）把这张图彻底打开：为什么要四个出入口、边函数怎么决定"继续循环还是退出"，
以及**没有工具时图会退化成什么样子**——你会看到 `create_agent(tools=[])` 的图少了一整个节点。

**留给你的三问**（答不上来就回看本章对应小节）：

1. `@tool` 的 docstring 最终出现在哪里？（⑤.3 / ⑥.2）
2. 为什么 `invoke` 返回的是 4 条消息而不是 1 条？（⑤.5 / ⑥.1）
3. 想把"用户偏好"存下来跨会话用，该挂什么参数？（④ 第 3 条，答案在 ch06）
"""),
]
