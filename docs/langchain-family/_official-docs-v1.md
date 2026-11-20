# LangChain v1 官方文档要点（抓取快照 v1）

> 用途：`notebooks/langchain/` 系列的事实底稿。所有结论都指明官方出处，便于核对。
> 抓取时间：2026-11（本地 `langchain 1.4.6` / `langchain-core 1.6.12`）。
> 本文只是**摘要**，不是教程；教程见 `notebooks/langchain/`。

## 0. 抓取方式（自己复核时用）

官方文档站已改为**在页面 URL 后加 `.md` 直接返回 Markdown 源**，比爬 HTML 干净得多：

```bash
curl -sL https://docs.langchain.com/oss/python/langchain/agents.md
```

`llms.txt` 也已改成多级索引，按主题分卷，例如：
`https://docs.langchain.com/_llms/agent-development-lifecycle/build/python.txt`

## 1. 唯一入口：`create_agent`

- `create_react_agent` 是 0.x 的东西，v1 **已废弃**，别再搜到就用。
- `prompt=` 改名为 **`system_prompt=`**。
- 本地实测签名（`langchain 1.4.6`）：
  ```python
  create_agent(model, tools=None, system_prompt=None, middleware=(),
               response_format=None, state_schema=None, context_schema=None,
               checkpointer=None, store=None, interrupt_before=None,
               interrupt_after=None, debug=False, name=None, cache=None,
               transformers=None)
  ```
- 出处：<https://docs.langchain.com/oss/python/langchain/agents>

## 2. 模型：`init_chat_model` 与直接构造等价，但自定义端点必须写全

- 官方把 `init_chat_model("openai:gpt-...")` 和 `ChatOpenAI(...)` 视为并列选项。
- **自定义 `base_url`（本机 Ollama、各类兼容端点）必须分开传**，短串 `"provider:model"` 走不到自定义端点：
  ```python
  ChatOpenAI(model="qwen3:latest", base_url="http://localhost:11434/v1", api_key="ollama")
  # 或 init_chat_model(model="qwen3:latest", model_provider="openai", base_url="...")
  ```
- `create_agent(model="裸模型名")` 会报 `ValueError: Unable to infer model provider`——
  它的 provider 推断表里确实有 `ollama`，但那条路走 `langchain-ollama`（另一套包），
  用 OpenAI 兼容端点时请显式构造。
- `reasoning_effort` 官方支持列表**不含 ChatOllama**；本地 qwen3 的思考开关不要用它。
- 出处：<https://docs.langchain.com/oss/python/langchain/models>

## 3. 工具：注入统一走 `ToolRuntime`

- `InjectedState` / `InjectedStore` / `InjectedToolCallId` **全部废弃**，统一换成 `ToolRuntime`：
  ```python
  @tool
  def whoami(runtime: ToolRuntime) -> str:
      """..."""
      return runtime.state.get("user_name", "?")
  ```
- 工具错误处理：`@wrap_tool_call` 里捕获后返回 `ToolMessage`；或用
  **`ToolErrorMiddleware(on_error=fn)`**，`fn(exc, request) -> str | None`，
  返回 `None` 的异常照旧往上抛（显式白名单，不传 `on_error` 直接 `ValueError`）。
- `@tool(return_direct=True)` 要生效，需要**该步被调用的全部工具**都设了它。
- 出处：<https://docs.langchain.com/oss/python/langchain/tools>

## 4. 结构化输出：结果不在 `messages` 里

- 入口：`create_agent(..., response_format=Schema)`；结果读 **`result["structured_response"]`**。
- `ToolStrategy(schema, *, tool_message_content=None, handle_errors=True)`
  把 schema 伪装成工具，只需端点支持 tool calling。
- `ProviderStrategy(schema, *, strict=None)` 走端点原生 `json_schema`，**很多本地端点不支持**。
- 传 `dict` 形式的 JSON Schema 必须显式包策略（`ToolStrategy(dict_schema)`）。
- 旧的 prompted output `("prompt", Schema)` 写法**已删除**；`OutputFixingParser` 搬进了 `langchain-classic`。
- 出处：<https://docs.langchain.com/oss/python/langchain/structured-output>

## 5. 短记忆：checkpointer + thread_id

- `create_agent(..., checkpointer=InMemorySaver())`，调用时 `config={"configurable": {"thread_id": "..."}}`。
- `AgentState` 内置字段只有 `messages`；要更多字段用 `state_schema=`。
- 默认 `recursion_limit` 是 **9999**（不是 25），死循环要自己用 `ModelCallLimitMiddleware` 兜。
- 出处：<https://docs.langchain.com/oss/python/langchain/short-term-memory>

## 6. 中间件：6 个钩子，顺序"进正序 / 出逆序 / wrap 洋葱"

- 钩子：`before_agent` / `before_model` / `after_model` / `after_agent` / `wrap_model_call` / `wrap_tool_call`
  （每个都有 `a*` 异步版）。
- 装饰器写法：`@before_model`、`@after_model`、`@wrap_model_call`、`@dynamic_prompt`、`@hook_config`。
- 顺序：**before 按列表正序；after 按列表逆序；wrap 第一个最外层**（"洋葱"）。
- 跳转：钩子返回 `{"jump_to": "end" | "tools" | "model"}` 可改变下一步去向。
- `ModelRequest` **不可变**，改请求要 `request.override(...)` 造新的。
- 内置件（本机 64 个导出里常用的）：
  `ModelCallLimitMiddleware(run_limit/thread_limit/exit_behavior)`、
  `ModelRetryMiddleware(max_retries/retry_on/on_failure/initial_delay)`、
  `ToolRetryMiddleware`、`ToolErrorMiddleware(on_error=...)`、
  `SummarizationMiddleware(model, trigger=("messages", N), keep=("messages", M))`、
  `HumanInTheLoopMiddleware(interrupt_on={...})`、`PIIMiddleware`、`TodoListMiddleware`、
  `ContextEditingMiddleware`、`LLMToolSelectorMiddleware`、`ShellToolMiddleware`、
  `FilesystemFileSearchMiddleware`、`LLMToolEmulator`。
- 出处：<https://docs.langchain.com/oss/python/langchain/middleware/custom>

## 7. 流式：`stream_mode` 只剩三种

- `updates` / `messages` / `custom`；`values` 等旧模式不再是主推。
- 统一 `version="v2"`，事件是 `StreamPart(type/ns/data)`。
- 节点名从 `"agent"` 改成了 **`"model"`**（读 `updates` 时会看到）。
- 父图要收到子图 token，需要 `subgraphs=True` 并看 `ns`。
- 出处：<https://docs.langchain.com/oss/python/langchain/streaming>

## 8. 版本门槛（照抄，别猜）

| 能力 | 最低版本 |
|---|---|
| `ModelRefusalMiddleware` | `langchain >= 1.4.9`（本机 1.4.6 **不够**） |
| middleware `transformers` | `langchain >= 1.3.2` |
| `strict` 结构化输出 | `langchain >= 1.2` |
| `reasoning_effort` | `langchain-core >= 1.5.2` + `langchain-openai >= 1.4.1` |

## 9. 消息：`content_blocks` 是跨 provider 的归一化形态

- `message.text` 是**属性**（v2 里方法形式已移除）。
- `message.content_blocks` 把不同 provider 的 content 统一成块列表（text / thinking / image / tool_use …）。
- 出处：<https://docs.langchain.com/oss/python/langchain/messages>

## 10. 坑：官方示例里的模型名是**假的**

`gpt-6.1-sol`、`claude-sonnet-5`、`gemini-4-hydrogen`、`gpt-5.4-mini` 这一类的名字
是文档示例中的占位值，照抄必然 404。**一律换成本机 `ollama list` 里真实存在的 tag**
（本机：`qwen3:latest`、`qwen2.5-coder:7b`、`bge-m3:latest`）。

## 11. 尚未抓到的页面（下次补）

- `messages.md` 的完整内容（只拿到要点）
- `middleware/overview.md`、`middleware/built-in.md` 全表
- `multi-agent/index.md`（subgraph / handoff 的官方推荐形态）
- Ollama 集成页（`langchain-ollama` 官方写法）
