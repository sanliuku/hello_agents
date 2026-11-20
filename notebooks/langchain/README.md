# LangChain v1 可执行教程（notebook 版）

九本 notebook，与教材 `docs/langchain-family/langchain_learn/00-syllabus.md` 的 **Part I（ch00–ch08）1:1 对应**。
取向是**教怎么用**：每一章都能从头跑到尾，输出是真实运行得到的，不是截图。

| # | notebook | 主题 | 对应教材 |
|---|---|---|---|
| 0 | [ch00-setup-and-map.ipynb](ch00-setup-and-map.ipynb) | 环境、地图、第一个 agent | `01-ch00-environment-and-map.md` |
| 1 | [ch01-invoke-anatomy.ipynb](ch01-invoke-anatomy.ipynb) | 一次 `invoke` 到底做了什么 | `02-ch01-what-invoke-does.md` |
| 2 | [ch02-messages.ipynb](ch02-messages.ipynb) | Message 解剖与一次往返 | `03-ch02-message-anatomy.md` |
| 3 | [ch03-models.ipynb](ch03-models.ipynb) | Model 层：选型、参数、绑工具 | `04-ch03-model-layer.md` |
| 4 | [ch04-tools.ipynb](ch04-tools.ipynb) | Tool 层：写法、校验、错误 | `05-ch04-tool-layer.md` |
| 5 | [ch05-state-and-reducer.ipynb](ch05-state-and-reducer.ipynb) | State 与 Reducer | `06-ch05-state-and-reducer.md` |
| 6 | [ch06-persistence.ipynb](ch06-persistence.ipynb) | 会话持久化与 thread_id | `07-ch06-checkpoint-and-thread.md` |
| 7 | [ch07-structured-output.ipynb](ch07-structured-output.ipynb) | 结构化输出 | `08-ch07-structured-output.md` |
| 8 | [ch08-middleware.ipynb](ch08-middleware.ipynb) | Middleware 钩子与内置件 | `09-ch08-middleware-hooks.md` |

## 每章的结构（七节，固定）

1. **你会得到什么** —— 本章的产出与完成标志
2. **环境与依赖** —— 本章需要什么才能跑
3. **符号与变量** —— 后面的公式/变量表
4. **原理** —— 够用就停，不拆源码
5. **实现** —— 你敲的代码，带预期输出
6. **验证 / 破坏实验 / 认知修正 / 排错表** —— 故意弄坏，看它怎么坏
7. **结论 + 三问** —— 收束与自检

## 怎么跑

### 1. 先起模型服务（CPU 模式，别抢 GPU）

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
$env:GGML_VK_VISIBLE_DEVICES="-1"
$env:OLLAMA_VULKAN="false"
ollama serve
```

首次推理要 90 秒左右（模型换入内存），之后每轮 10–20 秒。**这不是卡死。**

### 2. 在 VS Code 里逐格跑

选中 `.venv\Scripts\python.exe` 作为解释器，打开任意 `.ipynb`，`Run All`。

共享工具在 [`../_nb_common.py`](../_nb_common.py)：环境变量、模型工厂、计时器、断言助手、
消息打印。**不要复制它，只 import。**

### 3. 命令行批量验证（一条命令跑完全部）

```powershell
.\.venv\Scripts\python.exe scripts\nb_run.py notebooks\langchain --manifest
```

- 默认 **in-process** 模式：在同一个进程里按顺序执行每个 code cell，把输出写回 `.ipynb`
- 想用真 Jupyter 内核（在你本机、没有沙箱限制时）：`--kernel`
- `--manifest` 会在 `manifests/` 下写一份运行指纹（时间、解释器、逐本耗时、失败 cell）

### 4. 重新生成 notebook（改了 `scripts/nbgen/ch*.py` 之后）

```powershell
.\.venv\Scripts\python.exe scripts\nbgen\build.py           # 全部
.\.venv\Scripts\python.exe scripts\nbgen\build.py ch03      # 单章
```

## 约定

- **真跑，不留假输出**：所有 cell 都能执行；失败就让它失败（⑥ 节的破坏实验会故意报错）
- **降级可见**：模型没按预期调工具时，输出 `[WARN]` 并给出排查方向，不静默通过
- **不读源码**：讲"怎么用 + 为什么这样设计"，需要深入时给官方链接

## 实测耗时（CPU 推理，qwen3:latest）

| notebook | 耗时 | notebook | 耗时 |
|---|---|---|---|
| ch00 | 31s | ch05 | 49s |
| ch01 | 91s | ch06 | 93s |
| ch02 | 75s | ch07 | 83s |
| ch03 | **522s（8.7 分钟）** | ch08 | 61s |
| ch04 | 83s | 全量 | **18.1 分钟，9/9 通过** |

ch03 最慢：它要把同一个问题分别用不同参数/bind_tools 跑好几遍，属于**故意**的多轮真调用。
如果嫌慢，把 `.env` 里的 `LLM_MODEL_ID` 换成 `qwen2.5-coder:7b`（更小更快，但工具调用能力弱一些）。

## 六个真实踩过的坑（本仓库实测，别再花时间重踩）

1. **`LLM_TIMEOUT` 必须够大**：`.env` 默认给到 `300`。CPU 推理单轮 60–120s，给 60 会随机 `OpenAITimeoutError`。
2. **`@tool` 必须有 docstring**：没有就 `ValueError: Function must have a docstring if description not provided.`——v1 在装饰期就拒绝，不是"调用率下降"。
3. **`@tool` 第一个位置参数是名字**：描述要用 `description=` 关键字传，`@tool("获取天气")` 是把名字设成了"获取天气"。
4. **同一个中间件类不能挂两次**：`ValueError: Please remove duplicate middleware instances`。要两个同类实例，就用工厂函数在内部 `class` 并改 `__name__/__qualname__`。
5. **`ToolErrorMiddleware` 必须给回调**：`requires 'on_error' and/or 'aon_error'`；返回 `None` 表示"异常继续上抛"。
6. **`state_schema` 里的 `TypedDict` 用在 in-process runner 里**：命名空间必须是 `sys.modules["__main__"].__dict__`，否则 pydantic 解析注解时 `NameError: Annotated`（真内核不受影响）。

## 目录

```text
notebooks/
├── _nb_common.py            # 共享 preamble
└── langchain/               # 本目录：9 本 notebook + 这份 README
scripts/
├── nbgen/                   # 章节源（Python 字符串）→ build.py 渲染 .ipynb
└── nb_run.py                # 批量执行 + 校验 + manifest
manifests/                   # 每次批量运行的指纹
```
